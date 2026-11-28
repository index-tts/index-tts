from indextts.utils.common import de_tokenized_by_CJK_char


def test_restores_single_english_sentence_placeholder():
    tokenized = "你 好 世 界 是 HELLO WORLD 的 中 文"

    assert de_tokenized_by_CJK_char(tokenized) == "你好世界是HELLO WORLD的中文"


def test_restores_single_english_sentence_placeholder_lowercased():
    tokenized = "你 好 世 界 是 HELLO WORLD 的 中 文"

    assert (
        de_tokenized_by_CJK_char(tokenized, do_lower_case=True)
        == "你好世界是hello world的中文"
    )
