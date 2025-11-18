class Conversation: # change
    def __init__(self, system_prompt_mode="tutor", max_history_chars=2000):
        self.history = []  # List of (role, text) tuples: "user" or "assistant"
        self.system_prompt_mode = system_prompt_mode
        self.max_history_chars = max_history_chars

    def append_user(self, text: str):
        self.history.append(("user", text))

    def append_assistant(self, text: str):
        self.history.append(("assistant", text))

    def add(self, role: str, content: str):
        self.history.append({"role": role, "content": content})

    def get_context(self) -> str:
        return "\n".join(f"{turn['role']}: {turn['content']}" for turn in self.history)