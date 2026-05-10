from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

from openai import OpenAI

from vulcan.utils.run_logging import RunLogger


def _uses_max_completion_tokens(model: str) -> bool:
    name = str(model or "").lower()
    return name.startswith("gpt-5") or name.startswith("o1") or name.startswith("o3") or name.startswith("o4")


def image_path_to_data_url(image_path: str | Path) -> str:
    """把本地图片转为 OpenAI 兼容的 data URL；Agent 只传路径，不关心编码细节。"""
    path = Path(image_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


class OpenAICompatClient:
    """
    OpenAI Chat Completions 兼容层。

    该层集中处理图片编码、JSON response_format 和 LLM 调用日志
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_sec: int = 120,
        logger: RunLogger | None = None,
        enable_thinking: bool = False,
        thinking_budget: int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.logger = logger
        self.enable_thinking = bool(enable_thinking)
        self.thinking_budget = thinking_budget
        if not self.api_key:
            raise ValueError("model.api_key must be a real API key")
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout_sec,
        )

    def set_logger(self, logger: RunLogger | None) -> None:
        """运行目录创建后由 Orchestrator 注入日志器；Agent 无需感知日志系统。"""
        self.logger = logger

    def chat(
        self,
        *,
        model: str,
        system_prompt: str,
        user_text: str,
        image_paths: list[str] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        force_json: bool = False,
    ) -> str:
        user_content: Any
        if image_paths:
            items: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            for p in image_paths:
                items.append({"type": "image_url", "image_url": {"url": image_path_to_data_url(p)}})
            user_content = items
        else:
            user_content = user_text

        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if _uses_max_completion_tokens(model):
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens
        if force_json:
            payload["response_format"] = {"type": "json_object"}
        if self.enable_thinking:
            extra_body: dict[str, Any] = {"enable_thinking": True}
            if self.thinking_budget is not None:
                extra_body["thinking_budget"] = int(self.thinking_budget)
            payload["extra_body"] = extra_body

        resp = self.client.chat.completions.create(**payload)
        choices = resp.choices or []
        if not choices:
            raise RuntimeError("No choices returned from model")
        content = choices[0].message.content or ""
        if isinstance(content, str):
            response_text = content
        elif isinstance(content, list):
            # 兼容部分响应格式
            text_chunks: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_chunks.append(str(item.get("text", "")))
            response_text = "\n".join(text_chunks)
        else:
            response_text = str(content)

        if self.logger is not None:
            self.logger.log_llm_call(
                model=model,
                system_prompt=system_prompt,
                user_text=user_text,
                image_paths=image_paths,
                response_text=response_text,
                force_json=force_json,
            )
        return response_text
