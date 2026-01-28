import json
import re
from typing import List

import torch
from termcolor import colored
from transformers import AutoModelForCausalLM, AutoTokenizer


def escape_special_characters(json_str: str):
    json_str = json_str.replace("\n", "")
    json_str = json_str.replace("\r", "")
    json_str = json_str.replace("\t", "")
    json_str = json_str.replace("\\n", "")
    json_str = json_str.replace("\\r", "")
    json_str = json_str.replace("\\t", "")
    return json_str


def try_parse_tool_calls(content: str):
    tool_calls = []
    offset = 0
    for i, match in enumerate(re.finditer(r"<tool_call>\s*(.+?)\s*</tool_call>", content, re.DOTALL)):
        if i == 0:
            offset = match.start()
        func_str = match.group(1)
        for candidate in (func_str, escape_special_characters(func_str)):
            try:
                func = json.loads(candidate)
                tool_calls.append({"type": "function", "function": func})
                if isinstance(func.get("arguments"), str):
                    func["arguments"] = json.loads(func["arguments"])
                break
            except json.JSONDecodeError:
                continue
    if tool_calls:
        prefix = content[:offset].strip()
        return {"role": "assistant", "content": prefix if prefix else "", "tool_calls": tool_calls}

    return {"role": "assistant", "content": re.sub(r"<\|im_end\|>$", "", content)}


class QwenFunctionModel:
    def __init__(
        self,
        model_name_or_path: str,
        max_new_tokens: int = 512,
        temperature: float = 0.5,
    ) -> None:
        self.model_name = model_name_or_path
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.add_special_tokens({"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>"})
            self.model.resize_token_embeddings(len(self.tokenizer))
        self.conversation_history: List[dict] = []

    def add_message(self, message):
        self.conversation_history.append(message)

    def change_messages(self, messages):
        self.conversation_history = messages

    def display_conversation(self, detailed: bool = False):
        role_to_color = {
            "system": "red",
            "user": "green",
            "assistant": "blue",
            "function": "magenta",
        }
        print("before_print" + "*" * 50)
        for message in self.conversation_history:
            print_obj = f"{message['role']}: {message.get('content', '')} "
            if "function_call" in message:
                print_obj += f"function_call: {message['function_call']}"
            print(colored(print_obj, role_to_color.get(message["role"], "white")))
        print("end_print" + "*" * 50)

    def parse(self, functions, process_id, **args):
        tool_payloads = [{"type": "function", "function": item} for item in functions]
        text = self.tokenizer.apply_chat_template(
            self.conversation_history, tools=tool_payloads, add_generation_prompt=True, tokenize=False
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
            )
        output_text = self.tokenizer.batch_decode(outputs)[0][len(text) :]
        decoded_prompt_token_len = inputs.input_ids.shape[-1] - 2
        decoded_prediction_token_len = outputs.shape[-1] - 2

        message = try_parse_tool_calls(output_text)
        if message.get("tool_calls"):
            first_call = message["tool_calls"][0].get("function", {})
            message["function_call"] = {"name": first_call.get("name"), "arguments": first_call.get("arguments", {})}

        if process_id == 0:
            print(f"message: {message}")
            print(f"[process({process_id})]total tokens: {decoded_prediction_token_len}")

        return message, 0, decoded_prediction_token_len, decoded_prompt_token_len