"""Measure how well the search works on a fixed set of questions (eval/questions.json).

    python evaluate.py                  # all search modes, no LLM and no API key needed
    python evaluate.py --mode vector    # one mode: vector, hybrid or rerank
    python evaluate.py --llm            # also generate answers and check them (calls the LLM)

For questions the documents can answer, each mode is scored on the top-k excerpts:
  hit@1, hit@k   is an excerpt from a page with the answer ranked first / among the top k?
  MRR            mean reciprocal rank of that excerpt (1.0 = always ranked first)
  passage@k      stricter: does an excerpt contain the very words that answer the question?
                 (the right page has several excerpts, and only some of them help the LLM)

It also counts the questions refused without asking the LLM, because the best excerpt
is not good enough (config.MIN_RERANK_SCORE and MIN_SIMILARITY, see rag.answer.is_covered).
Refusing a question the documents answer is the worse mistake: nothing can repair it.

    python evaluate.py --calibrate      # how MIN_RERANK_SCORE was chosen, and its mistakes on other questions

Exits with status 1 if a score is below eval/thresholds.json, so it can guard changes in CI.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from rag import config

QUESTIONS = Path(__file__).parent / "eval" / "questions.json"
CALIBRATION = Path(__file__).parent / "eval" / "calibration.json"
CONFIRMATION = Path(__file__).parent / "eval" / "confirmation.json"
THRESHOLDS = Path(__file__).parent / "eval" / "thresholds.json"
MODES = ("vector", "hybrid", "rerank")
REFUSED_COST = 10  # refusing an answerable question, compared with letting one without an answer through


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


def choose_limit(answerable: list[float], unanswerable: list[float]) -> float:
    """The refusal limit with the lowest cost, halfway between two neighbouring scores.
    If two cost the same, the lower one, which refuses less."""
    scores = sorted({*answerable, *unanswerable})
    candidates = [scores[0] - 1] + [(a + b) / 2 for a, b in zip(scores, scores[1:])]

    def cost(limit: float) -> int:
        return REFUSED_COST * sum(s < limit for s in answerable) + sum(s >= limit for s in unanswerable)

    return min(candidates, key=lambda limit: (cost(limit), limit))


# ---------- report ----------


def table(scores: dict[str, dict[str, float]], n: int, k: int) -> str:
    def count(share: float) -> str:
        return f"{round(share * n)}/{n}"

    lines = [f"| Search mode | hit@1 | hit@{k} | MRR | passage@{k} |", "| --- | --- | --- | --- | --- |"]
    for mode, s in scores.items():
        lines.append(f"| `{mode}` | {count(s['hit@1'])} | {count(s['hit@k'])} | {s['mrr']:.2f} | {count(s['passage@k'])} |")
    return "\n".join(lines)


def ask_all(questions: list[str], k: int, mode: str) -> list[tuple[str, list]]:
    from rag.store import search

    return [(q, search(q, k, mode)) for q in questions]


def best_score(hits: list) -> float:
    """What the refusal is decided by: the reranker's score, or the similarity without it."""
    return max((h.similarity if h.relevance is None else h.relevance for h in hits), default=0.0)


def refusals(group: list[tuple[str, list]]) -> int:
    from rag.answer import is_covered

    return sum(not is_covered(question, hits) for question, hits in group)


def refusal_report(groups: dict[str, list[tuple[str, list]]]) -> str:
    lines = ["| Questions | refused | best score, min to max |", "| --- | --- | --- |"]
    for name, group in groups.items():
        scores = [best_score(hits) for _, hits in group]
        lines.append(f"| {name.replace('_', ' ')} | {refusals(group)}/{len(group)} | {min(scores):.2f} to {max(scores):.2f} |")
    return "\n".join(lines)


def calibrate(k: int) -> None:
    """Choose MIN_RERANK_SCORE on one set of questions and show the mistakes it makes on another.
    Neither is questions.json, which the gate uses."""
    from rag.answer import looks_english

    for path in (CALIBRATION, CONFIRMATION):
        data = json.loads(path.read_text(encoding="utf-8"))
        groups = {name: ask_all([q["question"] for q in data[name]], k, "rerank") for name in ("answerable", "czech_answerable")}
        groups |= {f"no answer, {name}": ask_all(group, k, "rerank") for name, group in data["unanswerable"].items()}
        print(f"\n{path.name}\n")
        for name, group in groups.items():
            print(name)
            for score, question in sorted((best_score(hits), q) for q, hits in group):
                print(f"  {score:7.2f}  {question}" + ("" if looks_english(question) else "  (not judged by the reranker)"))
        if path == CALIBRATION:
            english = {name: [best_score(hits) for q, hits in group if looks_english(q)] for name, group in groups.items()}
            limit = choose_limit(
                [s for name, scores in english.items() if "no answer" not in name for s in scores],
                [s for name, scores in english.items() if "no answer" in name for s in scores],
            )
            print(f"\nThe limit with the lowest cost is {limit:.2f}; MIN_RERANK_SCORE is {config.MIN_RERANK_SCORE}")
        print(f"\n{refusal_report(groups)}")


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
        how = "ANSWERED" if not ok else "refused by the LLM" if answer.used_llm else "refused without asking the LLM"
        print(f"  {'PASS' if ok else 'FAIL'}  {question}\n        {how}")
    return failures


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", choices=MODES, default=None, help="evaluate one search mode (default: all)")
    parser.add_argument("--llm", action="store_true", help="also generate and check answers (uses the API key)")
    parser.add_argument("-k", type=int, default=config.TOP_K, help=f"excerpts to retrieve (default {config.TOP_K})")
    parser.add_argument("--calibrate", action="store_true", help="choose MIN_RERANK_SCORE, show its mistakes on other questions, and exit")
    parser.add_argument("--markdown", type=Path, help="append the result tables to this file")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("-k must be at least 1")

    if args.calibrate:
        calibrate(args.k)
        return 0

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
    search("warm up", args.k, modes[-1])  # load the models, so that they don't count as search time
    for mode in modes:
        start = time.perf_counter()
        results = [search(q["question"], args.k, mode) for q in questions]
        seconds[mode] = (time.perf_counter() - start) / len(questions)
        ranks[mode] = [page_rank(hits, q["answers"]) for hits, q in zip(results, questions)]
        passages = [passage_rank(hits, q["answers"]) for hits, q in zip(results, questions)]
        scores[mode] = score(ranks[mode], passages)

    print(f"Rank of the first excerpt from a page with the answer (top {args.k}, - = not found)\n")
    print("  " + "  ".join(f"{m:>6}" for m in modes))
    for i, q in enumerate(questions):
        print("  " + "  ".join(f"{ranks[m][i] or '-':>6}" for m in modes) + f"  {q['question']}")
    report = [table(scores, len(questions), args.k)]
    print(f"\n{report[0]}\n")
    print("Seconds per question: " + ", ".join(f"{m} {seconds[m]:.2f}" for m in modes) + "\n")

    # ----- questions they can't, and questions in Czech: with the default mode, like the app
    mode = modes[-1]
    found = {"answerable": [(q["question"], hits) for q, hits in zip(questions, results)]}  # of the last mode
    found["czech"] = ask_all([q["question"] for q in data["czech"]], args.k, mode)
    found |= {name: ask_all(group, args.k, mode) for name, group in data["unanswerable"].items()}
    report.append(refusal_report(found))
    print(f"Refused without asking the LLM ({mode} search)\n\n{report[1]}\n")

    answers = {q["question"]: q["answers"] for q in questions}
    czech = [page_rank(hits, answers[q["translates"]]) for (_, hits), q in zip(found["czech"], data["czech"])]
    rank_of = dict(zip(answers, ranks[mode]))
    english = [rank_of[q["translates"]] for q in data["czech"]]
    report.append(
        f"Asked in Czech, {sum(r is not None for r in czech)}/{len(czech)} questions find the page in the top {args.k}; "
        f"the same questions in English {sum(r is not None for r in english)}/{len(english)} ({mode} search)."
    )
    print(report[2] + "\n")

    # ----- the gate
    failures = []
    if gated:
        failures = [f"{m}: {problem}" for m in modes for problem in below(scores[m], thresholds["modes"][m])]
        for name, allowed in thresholds["refused"][mode].items():
            n = refusals(found[name])
            if n > allowed.get("max", n):
                failures.append(f"{mode}: refuses {n} {name} questions, at most {allowed['max']} allowed")
            if n < allowed.get("min", n):
                failures.append(f"{mode}: refuses {n} {name} questions, needs at least {allowed['min']}")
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
