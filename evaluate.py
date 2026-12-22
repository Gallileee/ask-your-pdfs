"""Measure how well the search works on a fixed set of questions (eval/questions.json).

    python evaluate.py                  # all search modes, no LLM and no API key needed
    python evaluate.py --mode vector    # one mode: vector, hybrid or rerank
    python evaluate.py --llm            # also generate answers and check them (calls the LLM)

For questions the documents can answer, each mode is scored on the top-k excerpts:
  hit@1, hit@k   is an excerpt from a page with the answer ranked first / among the top k?
  MRR            mean reciprocal rank of that excerpt (1.0 = always ranked first)
  passage@k      stricter: does an excerpt contain the very words that answer the question?
                 (the right page has several excerpts, and only some of them help the LLM)

For questions they can't answer, retrieval alone can only say how many fall below the
similarity threshold (config.MIN_SIMILARITY) and are refused without asking the LLM.

Exits with status 1 if a score is below eval/thresholds.json, so it can guard changes in CI.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from rag import config

QUESTIONS = Path(__file__).parent / "eval" / "questions.json"
THRESHOLDS = Path(__file__).parent / "eval" / "thresholds.json"
MODES = ("vector", "hybrid", "rerank")


# ---------- metrics ----------


def page_rank(hits: list, answers: list[dict]) -> int | None:
    """Position of the first excerpt from a page with the answer (1 = top), None if there is none."""
    pages = {(a["file"], a["page"]) for a in answers}
    return next((i for i, h in enumerate(hits, 1) if (h.source, h.page) in pages), None)


def passage_rank(hits: list, answers: list[dict]) -> int | None:
    """Like page_rank, but the excerpt must also contain the words that answer the question."""
    evidence = {(a["file"], a["page"]): a["evidence"].lower() for a in answers}
    for i, h in enumerate(hits, 1):
        wanted = evidence.get((h.source, h.page))
        if wanted and wanted in h.text.lower():
            return i
    return None


def score(page_ranks: list[int | None], passage_ranks: list[int | None]) -> dict[str, float]:
    n = len(page_ranks)
    return {
        "hit@1": sum(r == 1 for r in page_ranks) / n,
        "hit@k": sum(r is not None for r in page_ranks) / n,
        "mrr": sum(1 / r for r in page_ranks if r) / n,
        "passage@k": sum(r is not None for r in passage_ranks) / n,
    }


def below(scores: dict[str, float], minimums: dict[str, float]) -> list[str]:
    """The scores that miss their minimum, described."""
    return [f"{name} is {scores[name]:.3f}, needs at least {low:.3f}" for name, low in minimums.items() if scores[name] < low]


# ---------- report ----------


def table(scores: dict[str, dict[str, float]], n: int, k: int) -> str:
    def count(share: float) -> str:
        return f"{round(share * n)}/{n}"

    lines = [f"| Search mode | hit@1 | hit@{k} | MRR | passage@{k} |", "| --- | --- | --- | --- | --- |"]
    for mode, s in scores.items():
        lines.append(f"| `{mode}` | {count(s['hit@1'])} | {count(s['hit@k'])} | {s['mrr']:.2f} | {count(s['passage@k'])} |")
    return "\n".join(lines)


def best_similarity(hits: list) -> float:
    # The same rule as in rag.answer.ask: the best excerpt decides, whatever its rank.
    return max((h.similarity for h in hits), default=0.0)


def similarity_report(groups: dict[str, list[float]]) -> str:
    low = config.MIN_SIMILARITY
    lines = [f"| Questions | below {low} (refused) | best similarity, min to max |", "| --- | --- | --- |"]
    for name, values in groups.items():
        refused = sum(v < low for v in values)
        lines.append(f"| {name} | {refused}/{len(values)} | {min(values):.2f} to {max(values):.2f} |")
    return "\n".join(lines)


def check_answers(data: dict, k: int) -> int:
    """Generate answers with the LLM and check them. Returns the number of failed questions."""
    from rag.answer import ask

    failures = 0
    print(f"\nAnswers from the LLM ({config.SEARCH_MODE} search)\n")
    for item in data["answerable"]:
        if "must_mention" not in item:
            continue
        answer = ask(item["question"], k)
        pages = {f"[{a['file']}, p. {a['page']}]" for a in item["answers"]}
        checks = {
            "cites expected page": bool(pages & set(answer.citations)),
            "key facts": all(term.lower() in answer.text.lower() for term in item["must_mention"]),
            "no made-up citations": not answer.unsupported_citations,
        }
        ok = all(checks.values())
        failures += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {item['question']}")
        print("        " + ", ".join(f"{name}: {'yes' if v else 'NO'}" for name, v in checks.items()))
    for question in (q for group in data["unanswerable"].values() for q in group):
        answer = ask(question, k)
        ok = answer.text == config.NOT_FOUND
        failures += not ok
        how = "ANSWERED" if not ok else "refused by the LLM" if answer.used_llm else "refused by the similarity threshold"
        print(f"  {'PASS' if ok else 'FAIL'}  {question}\n        {how}")
    return failures


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", choices=MODES, default=None, help="evaluate one search mode (default: all)")
    parser.add_argument("--llm", action="store_true", help="also generate and check answers (uses the API key)")
    parser.add_argument("-k", type=int, default=config.TOP_K, help=f"excerpts to retrieve (default {config.TOP_K})")
    parser.add_argument("--markdown", type=Path, help="append the result tables to this file")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("-k must be at least 1")

    from rag.store import search

    data = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    questions = data["answerable"]
    modes = [args.mode] if args.mode else list(MODES)
    gated = args.k == thresholds["k"]
    for mode in modes:
        if mode not in thresholds["modes"]:
            raise SystemExit(f"{THRESHOLDS.name} has no thresholds for {mode}")

    # ----- questions the documents can answer
    ranks: dict[str, list[int | None]] = {}
    scores: dict[str, dict[str, float]] = {}
    seconds: dict[str, float] = {}
    similarities: dict[str, list[float]] = {}
    search("warm up", args.k, modes[-1])  # load the models, so that they don't count as search time
    for mode in modes:
        start = time.perf_counter()
        results = [search(q["question"], args.k, mode) for q in questions]
        seconds[mode] = (time.perf_counter() - start) / len(questions)
        ranks[mode] = [page_rank(hits, q["answers"]) for hits, q in zip(results, questions)]
        passages = [passage_rank(hits, q["answers"]) for hits, q in zip(results, questions)]
        scores[mode] = score(ranks[mode], passages)
        similarities["answerable"] = [best_similarity(hits) for hits in results]  # of the last mode

    print(f"Rank of the first excerpt from a page with the answer (top {args.k}, - = not found)\n")
    print("  " + "  ".join(f"{m:>6}" for m in modes))
    for i, q in enumerate(questions):
        print("  " + "  ".join(f"{ranks[m][i] or '-':>6}" for m in modes) + f"  {q['question']}")
    report = [table(scores, len(questions), args.k)]
    print(f"\n{report[0]}\n")
    print("Seconds per question: " + ", ".join(f"{m} {seconds[m]:.2f}" for m in modes) + "\n")

    # ----- questions they can't, and questions in Czech: with the default mode, like the app
    mode = modes[-1]
    for name, group in data["unanswerable"].items():
        similarities[name] = [best_similarity(search(q, args.k, mode)) for q in group]
    report.append(similarity_report({name.replace("_", " "): values for name, values in similarities.items()}))
    print(f"Similarity threshold ({mode} search)\n\n{report[1]}\n")

    answers = {q["question"]: q["answers"] for q in questions}
    czech = [page_rank(search(q["question"], args.k, mode), answers[q["translates"]]) for q in data["czech"]]
    english = [page_rank(search(q["translates"], args.k, mode), answers[q["translates"]]) for q in data["czech"]]
    report.append(
        f"Asked in Czech, {sum(r is not None for r in czech)}/{len(czech)} questions find the page in the top {args.k}; "
        f"the same questions in English {sum(r is not None for r in english)}/{len(english)} ({mode} search)."
    )
    print(report[2] + "\n")

    # ----- the gate
    failures = []
    if gated:
        failures = [f"{m}: {problem}" for m in modes for problem in below(scores[m], thresholds["modes"][m])]
        limit = thresholds["similarity_threshold"]
        wrong = sum(v < config.MIN_SIMILARITY for v in similarities["answerable"])
        if wrong > limit["max_answerable_refused"]:
            failures.append(f"the similarity threshold refuses {wrong} answerable questions, at most {limit['max_answerable_refused']} allowed")
        right = sum(v < config.MIN_SIMILARITY for v in similarities["off_topic"])
        if right < limit["min_off_topic_refused"]:
            failures.append(f"the similarity threshold refuses {right} off-topic questions, needs at least {limit['min_off_topic_refused']}")
        verdict = "Quality gate FAILED:\n" + "\n".join(f"- {f}" for f in failures) if failures else "Quality gate passed."
    else:
        verdict = f"Quality gate not checked: the thresholds are for the top {thresholds['k']}, this run used {args.k}."
    report.append(verdict)
    print(verdict)

    if args.markdown:
        with args.markdown.open("a", encoding="utf-8") as f:
            f.write("\n\n".join(report) + "\n")

    wrong_answers = 0
    if args.llm:
        if args.mode:
            config.SEARCH_MODE = args.mode
        wrong_answers = check_answers(data, args.k)
        print(f"\n{wrong_answers} answer(s) failed." if wrong_answers else "\nAll answers passed.")
    return 1 if failures or wrong_answers else 0


if __name__ == "__main__":
    sys.exit(main())
