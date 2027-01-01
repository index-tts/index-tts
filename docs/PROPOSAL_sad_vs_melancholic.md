# Proposal: define the boundary between `悲伤` (sad) and `低落` (melancholic)

**Status**: Draft — awaiting maintainer input on the definition before implementation.

## 1. Background

`indextts/infer_v2.py` contains a documented workaround for the fact that the
QwenEmotion text analyzer cannot separate `悲伤` (sad) from `低落` (melancholic):

```python
# infer_v2.py:757-760
# TODO: the "低落" (melancholic) emotion will always be mapped to
# "悲伤" (sad) by QwenEmotion's text analysis. it doesn't know the
# difference. SEE: `self.melancholic_words` for current workaround.
```

```python
# infer_v2.py:766
self.melancholic_words = {
    "低落",
    "melancholy",
    "melancholic",
    "depression",
    "depressed",
    "gloomy",
}
```

```python
# infer_v2.py:889-895
# workaround for QwenEmotion's inability to distinguish "悲伤" (sad) vs "低落" (melancholic).
if any(word in text_input_lower for word in self.melancholic_words):
    content["悲伤"], content["低落"] = content.get("低落", 0.0), content.get("悲伤", 0.0)
```

The same logic is duplicated in `indextts/infer_v2_5.py` (lines 526-527, 972-978, 1098-1100).

We appreciate that this workaround was added intentionally and is clearly labelled as
temporary. This proposal is not a complaint about it — it is an attempt to retire it
properly, and it is blocked on a question only the maintainers can answer.

## 2. Why substring matching cannot be fixed by extending the word list

The current mechanism is a binary, whole-sentence swap triggered by six literal
substrings. We measured its failure modes with a sentence-embedding probe
(`BAAI/bge-small-zh-v1.5`, 183 MB, used only as a diagnostic instrument).

Two failure modes have different root causes:

### 2.1 Coverage gaps — fixable, but only by an ever-growing word list

| Input (ZH) | Intended | Probe weight `w` | Verdict |
|---|---|---|---|
| 我很低落 | melancholic | 0.844 | ok |
| 提不起任何劲 | melancholic | 0.996 | ok |
| 像被抽空了 | melancholic | 0.996 | ok |
| 心情压抑得喘不过气 | melancholic | 0.034 | wrong |
| 心里堵得慌 | melancholic | 0.210 | wrong |

Neither `压抑`, `喘不过气` nor `堵得慌` is in `melancholic_words`, so these sentences
keep their original `悲伤` score and never reach `低落` at all.

### 2.2 Negation and quotation — **not** fixable by any word list

| Input (ZH) | Intended | Probe weight `w` | Verdict |
|---|---|---|---|
| 我一点都不低落 | neutral | 0.946 | wrong |
| 低落这个词怎么念 | neutral | 0.911 | wrong |

Both contain the literal substring `低落`, so both trigger the swap. The first sentence
explicitly denies the emotion; the second merely mentions the word. A substring check
cannot distinguish "is melancholic" from "says the word melancholic", no matter how many
synonyms are appended.

Note that the two failure modes pull in opposite directions: adding more synonyms
(2.1) makes the negation problem (2.2) strictly worse.

## 3. The actual blocker: there is no agreed definition

We can build a small three-way classifier (`sad` / `melancholic` / `not applicable`)
that handles negation and quotation without difficulty. What we cannot do is decide
**what the labels should be**, because `悲伤` and `低落` have no universally agreed
boundary in the project, and the vocabulary is genuinely ambiguous in both Chinese and
English.

Concretely: given the sentence 「这些年的时光终究是错付了」, is it `悲伤` or `低落`?
A reasonable annotator can defend either answer. If we label 300 sentences with our own
private rule and train on them, we will ship a model that reproduces *our* opinion,
not the project's intent — which is no better than the current word list, just more
expensive and harder to inspect.

**Therefore we are asking for a definition before writing the model.**

### Questions for maintainers

1. **Is `低落` a sub-dimension of `悲伤`, or an independent category?**
   - (a) Independent: a sentence is `sad` XOR `melancholic`.
   - (b) Sub-dimension: `低落` is low-intensity, long-duration `悲伤`; both may be non-zero.
   Currently the code assumes (a) by swapping values. Is that the intended semantics?

2. **Should the boundary be drawn by cause, by intensity, or by duration?**
   For example, one plausible rule is:
   - `悲伤` = grief with an identifiable trigger / event (loss, insult, bad news)
   - `低落` = diffuse low mood with no identifiable trigger (「提不起劲」, 「心里堵得慌」)

   This rule is teachable, auditable, and can be written into an annotation guide.
   Would maintainers accept it, or is there a different rule already in mind?

3. **Is a small auxiliary embedding model acceptable as an optional dependency?**
   - Size: roughly 180 MB (bge-small class) to ~1.2 GB (0.6B class), CPU-runnable.
   - Would be opt-in, default off, and fall back to the existing word list when disabled.
   - Alternatively we can keep zero new dependencies by using a few-shot prompt against
     the existing QwenEmotion model — lower cost, lower expected accuracy.

## 4. Proposed implementation (after the definition is settled)

If maintainers confirm a definition, we intend to submit a follow-up PR that:

1. Adds a three-way classifier (`sad` / `melancholic` / `n_a`) over the input text.
   - Prefer the zero-dependency option (few-shot prompt) if it proves sufficient.
   - Fall back to a small embedding + linear head if few-shot is not accurate enough.
2. Only intervenes when `悲伤` or ` melancholic` would otherwise be non-zero.
   - Redistributes the *combined* mass rather than assigning values independently:
     `content["悲伤"] = total * (1 - w)` and `content["低落"] = total * w`,
     preserving the existing ≥ 0.8 total-score clamp downstream.
3. Keeps `melancholic_words` as a fallback and exposes a switch to disable the new path.
4. Applies the same change to both `infer_v2.py` and `infer_v2_5.py`.
5. Ships an annotation guide plus the evaluation set used, so the rule is inspectable.

## 5. Relationship to existing PRs

This is independent of #849 (`fix(qwen_emotion): keep English emotion keys instead of
silently falling back to calm`), which concerns key naming and fallback behaviour, not
the `sad`/`melancholic` boundary. This proposal is intentionally a documentation-only
draft so it can be discussed without holding up #849.

---

## 中文摘要

`infer_v2.py` 现有的 `melancholic_words` 是一个由六个关键词触发的整句二元对调，
作为 QwenEmotion 无法区分「悲伤/低落」的临时绕行方案。我们实测确认两类失败：

- **覆盖不足**：「心情压抑得喘不过气」「心里堵得慌」不含词表关键词，永远进不了低落。
- **否定与引用失效**：「我一点都不低落」「低落这个词怎么念」都命中关键词，被误判。

后者是子串匹配的固有缺陷，扩充词表无法修复，且会让前者恶化。

技术上做一个三元分类器（悲伤/低落/不适用）不难，真正的阻塞点是**项目对这两者的
界定并未确立**。因此本提案先请求维护者确认三件事：低落是否为悲伤的子维度、边界
应按诱因还是强度划分、以及是否接受引入可选的小型嵌入模型。定义为定后我们再提实现。

## 参考资料

- `indextts/infer_v2.py`: 754, 757-760, 761, 765, 766-772, 889-895
- `indextts/infer_v2_5.py`: 526-527, 972-978, 1098-1100
- QwenEmotion head: `Qwen3ForCausalLM`, hidden 1024, 28 layers, bf16, 8-dim JSON output
- Diagnostic probe: `BAAI/bge-small-zh-v1.5` (183 MB), 15 hand-written sentences
  (melancholic / sad / negation / quotation), used only to confirm failure modes,
  not proposed as the production classifier.
