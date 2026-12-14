# Five Modern AI Concepts

## 1. Transformers
A Transformer is a neural network architecture that reads a whole sequence at once and uses **self-attention** to decide which words matter for understanding each other word. In "The trophy didn't fit in the suitcase because *it* was too big", attention lets the model link "it" to "trophy". Older models (RNNs/LSTMs) read word by word, which was slow and forgot long-range context. Transformers train in parallel on GPUs and scale well, which is why almost every modern model (ChatGPT, Claude, Gemini, BERT, image and speech models) is built on them. *In this project:* both the embedding model (MiniLM) and the LLM are Transformers.

## 2. BERT vs GPT
Both are Transformers, but they use different halves of the design.

| | BERT (encoder) | GPT (decoder) |
|---|---|---|
| Reads text | Both directions at once | Left to right only |
| Trained to | Fill in masked words | Predict the next word |
| Good at | Understanding: classification, search, embeddings | Generating: chat, writing, code |
| Output | A representation of the text | New text, one token at a time |

*Example:* BERT-style models decide whether a review is positive or turn a sentence into an embedding; GPT-style models write the reply. *In this project:* an encoder-type model creates embeddings for retrieval, and a decoder-type LLM writes the answer.

## 3. LoRA (Low-Rank Adaptation)
Fully fine-tuning a large model means updating billions of weights, which needs lots of GPU memory. LoRA **freezes** the original weights and adds small trainable "adapter" matrices (two thin low-rank matrices whose product approximates the weight update). Only these adapters, often under 1% of the parameters, are trained. This makes fine-tuning cheap, the saved adapter is only a few MB, and you can swap different adapters on one base model. *Example:* adapting a general LLM to write in a company's support-ticket style on a single consumer GPU. (QLoRA goes further by also quantizing the frozen base model.)

## 4. RAG vs Fine-Tuning
- **RAG** gives the model knowledge *at question time*: retrieve relevant text from your documents and put it in the prompt. Knowledge stays outside the model, so updating it just means re-indexing a document, and answers can cite sources, which reduces hallucination.
- **Fine-tuning** changes the model's *weights* using training examples. It is best for teaching a style, format, tone or specialised skill, but it's costlier, goes stale as facts change, and can't reliably "memorise" facts.

**When to use which:** use RAG for changing or private factual knowledge (course handbook, company policies, product docs). Use fine-tuning for consistent behaviour (always reply in a given JSON format or brand voice). They can be combined. *This project* uses RAG because the handbook's facts must be accurate and replaceable.

## 5. AI Agents
A traditional LLM chatbot takes a message and returns text — one step, no actions. An **AI agent** wraps an LLM in a loop: it **plans** a goal into steps, **uses tools** (search, code execution, databases, APIs), **observes** the results, keeps **memory**, and repeats until the task is done. *Example:* asked to "book the cheapest train to Lahore on Friday", a chatbot describes how to do it, while an agent searches timetables, compares prices, fills the booking form and confirms. Our RAG app is a first building block: retrieval could become one *tool* an agent calls, alongside others. Agents bring extra risks (wrong actions, cost, security), so they usually need guardrails and human approval for important steps.
