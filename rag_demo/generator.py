import os


class Generator:
    def __init__(self, model=None):
        self.model = model or "gpt-4o-mini"
        self._client = None
        if os.environ.get("OPENAI_API_KEY"):
            from openai import OpenAI

            self._client = OpenAI()

    def build_prompt(self, question, contexts):
        joined = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        return (
            "Answer the question using only the context below. "
            "If the context is insufficient, say you do not know.\n\n"
            f"Context:\n{joined}\n\nQuestion: {question}\nAnswer:"
        )

    def generate(self, question, contexts):
        if not self._client:
            return self._template_answer(question, contexts)
        prompt = self.build_prompt(question, contexts)
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content.strip()

    def _template_answer(self, question, contexts):
        lines = [f"(No OPENAI_API_KEY set — showing retrieved context for '{question}')", ""]
        for i, c in enumerate(contexts):
            lines.append(f"[{i + 1}] {c}")
        return "\n".join(lines)
