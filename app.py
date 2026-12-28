"""Web UI: ask questions, see the pages behind the answers, add and remove documents.

    streamlit run app.py
"""

import re
from dataclasses import dataclass

import streamlit as st

from rag import config
from rag.answer import Answer, ask, write_answer
from rag.library import Document, Rejected, add_pdf, list_documents, remove_pdf
from rag.llm import pick_provider
from rag.store import Hit, warm_up
from rag.view import Unavailable, show_page


def plain(text: str) -> str:
    """File names and messages may contain characters that Markdown would format."""
    return re.sub(r"([*#+\-.])", r"\\\1", without_links(text))


def without_links(text: str) -> str:
    """Markdown that keeps bold text and lists, but shows links, images, code and HTML as they were typed.

    An uploaded PDF can talk the model into writing a link to a fake login page, or an image whose
    address leaks the question and which the browser loads without a click."""
    text = re.sub(r"([\\`_{}\[\]()!|<>~$:])", r"\\\1", text)
    # Bare addresses become links even when they are escaped. An invisible character in them prevents it.
    return re.sub(r"(?i)(https?\\:/|www(?=\.)|@)", "\\1\u2060", text)


def count(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def megabytes(size: int) -> str:
    return f"{size / 1024:.0f} KB" if size < 100 * 1024 else f"{size / 1024 / 1024:.1f} MB"


def short(name: str, length: int = 32) -> str:
    """For buttons. The end stays, because names often differ there."""
    return plain(name if len(name) <= length else name[: length // 2] + "…" + name[-length // 2 + 1 :])


# ---------- asking ----------


def ask_tab(documents: list[Document]) -> None:
    indexed = any(d.chunks for d in documents)
    if not indexed:
        st.info("There is nothing to search yet. Add a PDF in the Documents tab.")
    with st.form("ask"):
        question = st.text_input("Question", placeholder="What are the four functions of the AI RMF Core?")
        k = st.slider("Excerpts to retrieve", 1, 15, min(max(config.TOP_K, 1), 15))
        submitted = st.form_submit_button("Ask", type="primary", disabled=not indexed)
    # Kept in the session, so that a click elsewhere neither loses the answers nor pays for them again.
    conversation: list[Turn] = st.session_state.setdefault("conversation", [])
    if submitted and question.strip():
        conversation.clear()
        get_answer(conversation, question.strip(), k)
    for i, turn in enumerate(conversation):
        show_turn(conversation, i, turn)
    if conversation:
        # A new key for every turn empties the box after an answer, and keeps the question after an error.
        with st.form(f"follow-up {len(conversation)}"):
            question = st.text_input("Follow-up question", placeholder="And how long does that take with BERT?")
            submitted = st.form_submit_button("Ask follow-up", disabled=not indexed)
        if submitted and question.strip() and get_answer(conversation, question.strip(), conversation[-1].k):
            st.rerun()
    if error := st.session_state.pop("error", None):
        st.error(plain(error))


@dataclass
class Turn:
    typed: str
    k: int
    answer: Answer


def get_answer(earlier: list[Turn], question: str, k: int) -> bool:
    """Add the answer to the conversation. The question may refer to the turns before it.

    What was found is shown, and kept, before the language model has replied. If it never does, that is what there is."""
    turn: Turn | None = None
    waiting = st.empty()

    def found(answer: Answer) -> None:
        nonlocal turn
        turn = Turn(question, k, answer)
        earlier.append(turn)
        # Without buttons: a click would have to wait for the reply too.
        with waiting.container():
            st.caption("These excerpts were found. The language model is writing the answer.")
            for h in answer.hits:
                show_excerpt(h)

    try:
        with st.spinner("Searching and answering..."):
            answer = ask(question, k, earlier=[t.answer for t in earlier], on_found=found)
            if turn:
                turn.answer = answer
            else:  # nothing to ask the language model about
                earlier.append(Turn(question, k, answer))
    except SystemExit as e:  # how the command line reports a missing API key or an empty index
        st.session_state.error = str(e)
        return False
    except Exception as e:  # no connection, a wrong API key, too many requests, ...
        st.session_state.error = f"There is no answer, something went wrong: {str(e)[:300]}"
        return False
    finally:
        waiting.empty()
    return True


def ask_anyway(conversation: list[Turn]) -> None:
    last = conversation[-1]
    try:
        last.answer = ask(last.answer.question, last.k, ask_anyway=True)
    except SystemExit as e:
        st.session_state.error = str(e)
    except Exception as e:
        st.session_state.error = f"There is no answer, something went wrong: {str(e)[:300]}"


def try_again(conversation: list[Turn]) -> None:
    """Only the language model: the excerpts are there."""
    last = conversation[-1].answer
    conversation[-1].answer = write_answer(last.question, last.hits)


def show_excerpt(h: Hit) -> None:
    relevance = "" if h.relevance is None else f", relevance {h.relevance:.1f}"
    st.markdown(f"**{plain(h.citation)}** similarity {h.similarity:.2f}{relevance}")
    st.text(h.text)


def show_turn(conversation: list[Turn], number: int, turn: Turn) -> None:
    result = turn.answer
    st.markdown(f"##### {without_links(turn.typed)}")
    if result.question != turn.typed:
        st.caption(f"Searched for: {without_links(result.question)}")
    if result.failed:
        st.error(plain(f"The language model gave no answer. Below is what was found in the documents. The reason: {result.failed}"))
        if turn is conversation[-1]:
            st.button("Try again", on_click=try_again, args=[conversation])
    else:
        st.markdown(without_links(result.text))
    if result.held_back:
        st.caption(plain(f"The language model wasn't asked: {result.held_back}. This can be wrong, a typo is enough."))
        if turn is conversation[-1]:
            st.button("Ask it anyway", on_click=ask_anyway, args=[conversation])
    # Only citations that were retrieved: the name and the page come from the index, not from the LLM.
    if cited := {h.citation: h for h in result.hits if h.citation in result.citations}:
        with st.container(horizontal=True):
            for citation in sorted(cited, key=result.citations.index):
                hit = cited[citation]
                label = f"{short(hit.source)}, p. {hit.page}"
                if st.button(label, key=f"page {number} {citation}", icon=":material/find_in_page:", help="Show the page"):
                    open_page(hit, [h.text for h in result.hits if h.citation == citation])
    if result.unsupported_citations:
        st.warning("Citations not among the retrieved excerpts: " + plain(", ".join(result.unsupported_citations)))
    with st.expander(f"Retrieved excerpts ({len(result.hits)})", expanded=bool(result.failed)):
        for i, h in enumerate(result.hits):
            show_excerpt(h)
            if st.button("Show on the page", key=f"excerpt {number} {i}", icon=":material/find_in_page:"):
                open_page(h, [h.text])


def open_page(hit: Hit, excerpts: list[str]) -> None:
    st.dialog(f"{short(hit.source, 60)}, p. {hit.page}", width="large")(page_dialog)(hit, excerpts)


def page_dialog(hit: Hit, excerpts: list[str]) -> None:
    try:
        with st.spinner("Drawing the page..."):
            view = show_page(hit.source, hit.page, excerpts)
    except Unavailable as e:
        st.error(plain(str(e)))
        return
    if view.missing == len(excerpts):
        st.warning(
            "The excerpt wasn't found on this page, so nothing is marked. In some scripts, like Arabic, the text can't be matched "
            "with the picture. It can also mean that the file has been replaced."
        )
    else:
        found = len(excerpts) - view.missing
        st.caption("Marked: " + ("the excerpt" if found == 1 else f"the {found} excerpts") + " found for the question.")
    st.image(view.png, width="stretch")


# ---------- documents ----------


def upload(files: list) -> list[tuple[bool, str]]:
    """Add the files one by one. One that can't be added doesn't stop the others."""
    results = []
    bar = st.progress(0.0)
    st.caption("Stay on this page until it is done. Anything you click stops it, and only finished files are kept.")
    for i, file in enumerate(files):

        def progress(share: float, text: str, i: int = i, name: str = file.name) -> None:
            bar.progress((i + share) / len(files), text=f"{plain(name)}: {text}")

        try:
            added = add_pdf(file.name, file.getvalue(), progress)
            results.append((True, f"{plain(added.name)} added: {count(added.pages, 'page')}, {count(added.chunks, 'excerpt')}"))
        except Rejected as e:
            results.append((False, f"{plain(file.name)} was not added: {plain(str(e))}"))
        except Exception as e:  # a full disk, a model that can't be downloaded, ...
            results.append((False, f"{plain(file.name)} was not added, something went wrong: {plain(str(e)[:300])}"))
    bar.empty()
    return results


def remove(name: str) -> None:
    try:
        remove_pdf(name)
        st.session_state.messages = [(True, f"{plain(name)} removed")]
    except Rejected as e:
        st.session_state.messages = [(False, f"{plain(name)} was not removed: {plain(str(e))}")]
    except Exception as e:
        st.session_state.messages = [(False, f"{plain(name)} was not removed, something went wrong: {plain(str(e)[:300])}")]


def documents_tab(documents: list[Document]) -> None:
    with st.form("upload", clear_on_submit=True, border=False):
        files = st.file_uploader(
            f"Add PDFs, up to {config.MAX_UPLOAD_MB} MB and {config.MAX_UPLOAD_PAGES} pages each", type="pdf", accept_multiple_files=True
        )
        submitted = st.form_submit_button("Add to the index", type="primary")
    if submitted and files:
        st.session_state.messages = upload(files)
        st.rerun()  # so that the list and the Ask tab see the new documents
    elif submitted:
        st.session_state.messages = [(False, "Choose a PDF first.")]

    for ok, message in st.session_state.pop("messages", []):
        (st.success if ok else st.error)(message)

    st.subheader(count(len(documents), "document"))
    for d in documents:
        with st.container(border=True, horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            details = f"{count(d.pages, 'page')}, {count(d.chunks, 'excerpt')}"
            if not d.chunks:
                details = "not in the index: add the same file here again to index it"
            size = "the file is gone" if d.size is None else megabytes(d.size)
            st.markdown(f"**{plain(d.name)}**  \n{details}, {size}")
            with st.popover(f"Remove {short(d.name)}"):
                st.markdown(f"Delete {plain(d.name)} from the index and from the folder? This can't be undone.")
                st.button(f"Delete {short(d.name)}", key=f"remove {d.name}", type="primary", on_click=remove, args=[d.name])

    st.caption(
        f"The files are kept in {plain(str(config.PDF_DIR))} and their text in {plain(str(config.DB_DIR))}, "
        "on the computer that runs this app. Everyone who can open this page can ask about them and remove them. "
        "To answer a question, the excerpts found for it are sent to the language model's provider."
    )


# ---------- page ----------

st.set_page_config(page_title="Ask Your PDFs", page_icon="📄")
st.title("Ask Your PDFs")
all_documents = list_documents()
try:
    model = "Answers by {} ({})".format(*pick_provider())
except SystemExit as e:
    model = f"{e} Until then you can manage documents, and see what is found for a question, but not get answers."
st.caption(plain(model))

tabs = st.tabs(["Ask", "Documents"])
with tabs[0]:
    ask_tab(all_documents)
with tabs[1]:
    documents_tab(all_documents)

# When the page is there: the models load while the first question is being typed.
if any(d.chunks for d in all_documents):
    warm_up()
