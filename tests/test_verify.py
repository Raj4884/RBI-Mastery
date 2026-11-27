from rbi_rag.generate import REFUSAL
from rbi_rag.models import Chunk, Hit
from rbi_rag.verify import verify_answer

SOURCE = (
    "Identity records must be retained for five years after an account is closed. "
    "Transaction records must be retained for ten years from the date of the transaction."
)


def _hits() -> list[Hit]:
    chunk = Chunk("d:p4:c0", "d", 4, SOURCE)
    return [Hit(chunk, 1.0, 1)]


def test_supported_sentence_is_kept():
    out = verify_answer("Transaction records must be retained for ten years. [S1]", _hits())
    assert not out.abstained
    assert len(out.claims) == 1 and not out.dropped
    assert out.text.endswith("[S1]")


def test_marker_before_or_after_period_both_work():
    a = verify_answer("Identity records are retained for five years [S1].", _hits())
    b = verify_answer("Identity records are retained for five years. [S1]", _hits())
    assert len(a.claims) == 1 and len(b.claims) == 1


def test_uncited_sentence_is_dropped():
    out = verify_answer("Transaction records must be retained for ten years.", _hits())
    assert out.abstained
    assert out.dropped[0].reason == "no citation"
    assert out.text == REFUSAL


def test_invented_number_is_dropped():
    out = verify_answer(
        "Transaction records must be retained for twelve years or 12 days. [S1]", _hits()
    )
    assert out.abstained
    assert "number not in cited source" in out.dropped[0].reason


def test_unknown_source_label_is_dropped():
    out = verify_answer("Transaction records must be retained for ten years. [S3]", _hits())
    assert out.abstained
    assert "unknown source" in out.dropped[0].reason


def test_unsupported_sentence_with_valid_citation_is_dropped():
    out = verify_answer(
        "Auditors visit branches every winter to inspect cash vaults. [S1]", _hits()
    )
    assert out.abstained
    assert "low support" in out.dropped[0].reason


def test_mixed_answer_keeps_good_and_reports_bad():
    raw = "Identity records must be retained for five years. [S1] The fine is 9 lakh rupees. [S1]"
    out = verify_answer(raw, _hits())
    assert len(out.claims) == 1
    assert len(out.dropped) == 1
    assert "9" in out.dropped[0].text


def test_refusal_passes_through_as_abstention():
    out = verify_answer(REFUSAL, _hits())
    assert out.abstained and not out.dropped
    assert out.text == REFUSAL


def test_numbers_match_regardless_of_comma_grouping():
    # Indian grouping (2,00,000) and plain digits (200000) are the same number.
    chunk = Chunk("d:p1:c0", "d", 1, "The penalty is up to 2,00,000 rupees for each instance.")
    out = verify_answer(
        "The penalty is up to 200000 rupees for each instance. [S1]", [Hit(chunk, 1.0, 1)]
    )
    assert not out.abstained
    assert len(out.claims) == 1
