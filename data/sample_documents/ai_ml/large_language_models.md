# Large Language Models

A large language model (LLM) is a transformer neural network trained on large amounts of text to predict
the next token. Through this simple objective, LLMs learn grammar, facts and reasoning patterns that let
them answer questions, summarise documents, write code and follow instructions.

## Tokens and Context Windows

LLMs read and write tokens rather than words. In English text one token is roughly four characters, or
about three quarters of a word. The context window is the maximum number of tokens the model can process
in a single request, counting both the prompt and the generated output. Text that does not fit in the
context window is simply not seen by the model, and very long prompts increase both cost and latency.

## Training Stages

Pre-training teaches a model general language ability from a large text corpus. Instruction tuning then
trains it on examples of instructions and good responses, and preference tuning, such as reinforcement
learning from human feedback, aligns its outputs with human judgements of helpfulness and safety.

## Decoding Parameters

Temperature controls randomness during generation. A temperature of 0 makes the model choose the most
likely token at each step, which produces focused and repeatable output; higher values produce more
varied and creative text. Top-p (nucleus) sampling restricts the choice to the smallest set of tokens
whose combined probability exceeds p. Factual question answering uses a low temperature, typically
between 0 and 0.3.

## Hallucination

A hallucination is fluent output that is not supported by facts or by the provided sources. LLMs
hallucinate because they generate plausible continuations rather than looking facts up, and their
training data has a cut-off date after which they know nothing. Hallucination is reduced by grounding the
model in retrieved documents, instructing it to answer only from the provided context, requiring citations
and allowing it to say that the information is not available.

## Adapting a Model: Prompting, RAG and Fine-Tuning

| Approach | What changes | Best for | Limitations |
|---|---|---|---|
| Prompt engineering | Only the instructions | Formatting, tone, simple tasks | Limited by the model's existing knowledge |
| Retrieval augmented generation | The context supplied at query time | Up-to-date or private knowledge with citations | Answer quality depends on retrieval quality |
| Fine-tuning | The model's weights | Consistent style, specialised formats, narrow tasks | Costly to update, does not reliably add new facts |

Fine-tuning teaches a model how to respond, while retrieval augmented generation supplies what it should
know. Knowledge that changes frequently should be provided through retrieval, because updating a document
index is far cheaper than retraining a model.

## Cost and Latency

LLM providers charge per token, usually with a higher price for output tokens than for input tokens. The
cost of a request therefore grows with the length of the prompt, the retrieved context and the answer.
Latency is dominated by the number of generated tokens, so concise answers are both cheaper and faster.
Caching responses to repeated questions and using smaller models for simple tasks reduce cost.

## Security Risks

Prompt injection occurs when untrusted text, such as a retrieved document or a user message, contains
instructions that try to override the system's instructions. Retrieved content must be treated as data,
not as instructions. LLM applications must not be given unrestricted tools such as arbitrary code
execution or database writes, and sensitive data must not be included in prompts sent to external
providers without approval.

Synthetic document created for a demonstration knowledge base.
