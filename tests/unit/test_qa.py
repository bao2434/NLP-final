from claimsqa.models.fake import FakeGenerator
from claimsqa.prompts import Prompts
from claimsqa.qa.answer import answer_question, build_qa_prompt, extraction_schema, parse_extraction

OPTS = {"A": "Insulin", "B": "Glucagon", "C": "Cortisol", "D": "Epinephrine"}


def test_schema_and_parse():
    assert extraction_schema(list("ABC"))["properties"]["answer"]["enum"] == ["a", "b", "c"]
    assert parse_extraction('{"answer": "b"}', list("ABCD")) == "B"
    assert parse_extraction('{"answer": "e"}', list("ABCD")) is None
    assert parse_extraction("no json", list("ABCD")) is None


def test_prompts():
    p = Prompts()
    assert "Contexts:" not in build_qa_prompt(p, "qa_no_context", "", "Q?", OPTS)
    full = build_qa_prompt(p, "qa", "Insulin lowers glucose.", "Q?", OPTS)
    assert "Insulin lowers glucose." in full and "D. Epinephrine" in full


def test_answer_roundtrip():
    r = answer_question(FakeGenerator(), Prompts(), "qa", "insulin lowers glucose", "Which?",
                        OPTS, {}, 42)
    assert r.parsed_option == "A" and set(r.latency) == {"qa", "answer_extraction"}


def test_batched_answers_equal_single_answers():
    from claimsqa.qa.answer import answer_questions
    items = [("qa_no_context", ""), ("qa", "insulin lowers glucose"),
             ("qa", "glucagon raises glucose"), ("qa", "insulin lowers glucose")]
    many = answer_questions(FakeGenerator(), Prompts(), items, "Which?", OPTS, {}, 42)
    for (qp, ctx), m in zip(items, many):
        one = answer_question(FakeGenerator(), Prompts(), qp, ctx, "Which?", OPTS, {}, 42)
        assert (m.prompt, m.raw_output, m.extraction_raw, m.parsed_option) == (
            one.prompt, one.raw_output, one.extraction_raw, one.parsed_option)
