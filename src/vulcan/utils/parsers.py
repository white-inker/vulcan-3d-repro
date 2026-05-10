from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class PlannerDecision:
    status: str  # edited|finished|impossible|invalid
    updated_instruction: str | None
    coordinate: list[float] | None
    raw_text: str
    source_hint: str | None = None
    source_coordinate: list[float] | None = None
    target_coordinate: list[float] | None = None


@dataclass
class EvaluatorResult:
    verdict: str
    score: int
    rationale: str
    raw_text: str


@dataclass
class ExecutorAction:
    phase: str  # tool_call | final_constraints | invalid
    tool_calls: list[dict[str, Any]]
    constraints: list[Any]
    analysis: str
    raw_text: str
    validation_errors: list[str]


SCORE_MAP = {"terrible": -2, "bad": -1, "fair": 0, "good": 1, "excellent": 2}


def _limit_words(text: str, max_words: int) -> str:
    words = str(text or "").strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(".,;:") + "..."
SUPPORTED_CONSTRAINTS = {"objectname", "closetopix", "contact", "nooverhang", "distance", "faceto", "backto", "rotate"}
CANONICAL_CONSTRAINT_NAMES = {
    "objectname": "ObjectName",
    "closetopix": "CloseToPix",
    "contact": "Contact",
    "nooverhang": "NoOverhang",
    "distance": "Distance",
    "faceto": "FaceTo",
    "backto": "BackTo",
    "rotate": "Rotate",
}


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    raw = text.strip()
    # 去掉 markdown fence
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw).strip()
    # 先整体解析
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # 再做 raw_decode，容忍前后杂质
    decoder = json.JSONDecoder()
    for i, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(raw[i:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _extract_block(text: str, start_tag: str, end_tag: str) -> str | None:
    p = re.compile(re.escape(start_tag) + r"\s*(.*?)\s*" + re.escape(end_tag), re.IGNORECASE | re.DOTALL)
    m = p.search(text)
    if not m:
        return None
    return m.group(1).strip()


def _parse_coordinate_text(text: str) -> list[float] | None:
    m = re.search(r"\[\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\]", text)
    if m:
        return [_clamp01(float(m.group(1))), _clamp01(float(m.group(2)))]
    m = re.search(r"\(\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\)", text)
    if m:
        return [_clamp01(float(m.group(1))), _clamp01(float(m.group(2)))]
    return None


def _parse_coordinate_value(value: Any) -> list[float] | None:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return [_clamp01(float(value[0])), _clamp01(float(value[1]))]
        except Exception:
            return None
    if isinstance(value, str):
        return _parse_coordinate_text(value)
    return None


def parse_planner_output(text: str) -> PlannerDecision:
    obj = _extract_json_obj(text)
    if obj is not None:
        status = str(obj.get("status", "invalid")).lower()
        updated = obj.get("updated_instruction")
        if updated is not None:
            updated = str(updated).strip()
        coordinate = _parse_coordinate_value(obj.get("coordinate"))
        target_coordinate = _parse_coordinate_value(obj.get("target_coordinate")) or coordinate
        source_coordinate = _parse_coordinate_value(obj.get("source_coordinate"))
        source_hint_raw = obj.get("source_hint")
        source_hint = str(source_hint_raw).strip() if source_hint_raw is not None else None
        if source_hint == "":
            source_hint = None

        if status in {"finished", "impossible"}:
            return PlannerDecision(status=status, updated_instruction=None, coordinate=None, raw_text=text)
        if status == "edited" and updated and coordinate is not None:
            return PlannerDecision(
                status="edited",
                updated_instruction=updated,
                coordinate=coordinate,
                raw_text=text,
                source_hint=source_hint,
                source_coordinate=source_coordinate,
                target_coordinate=target_coordinate,
            )
        return PlannerDecision(
            status="invalid",
            updated_instruction=updated,
            coordinate=coordinate,
            raw_text=text,
            source_hint=source_hint,
            source_coordinate=source_coordinate,
            target_coordinate=target_coordinate,
        )

    # 兼容旧格式 fallback
    lower = text.lower()
    if "<finished>" in lower:
        return PlannerDecision(status="finished", updated_instruction=None, coordinate=None, raw_text=text)
    if "<impossible>" in lower:
        return PlannerDecision(status="impossible", updated_instruction=None, coordinate=None, raw_text=text)
    instruction = _extract_block(text, "[updated_instruction]", "[end_of_updated_instruction]")
    coord_block = _extract_block(text, "[coordinate]", "[end_of_coordinate]")
    coordinate = _parse_coordinate_text(coord_block or text)
    if not instruction or coordinate is None:
        return PlannerDecision(status="invalid", updated_instruction=instruction, coordinate=coordinate, raw_text=text)
    return PlannerDecision(
        status="edited",
        updated_instruction=instruction,
        coordinate=coordinate,
        raw_text=text,
        target_coordinate=coordinate,
    )


def parse_constraints_output(text: str) -> list[Any]:
    obj = _extract_json_obj(text)
    if obj is not None:
        constraints = obj.get("constraints")
        if isinstance(constraints, list):
            return constraints

    # 兼容旧格式 fallback
    body = _extract_block(text, "[constraints]", "[end of constraints]")
    if body is None:
        return []
    constraints: list[Any] = []
    for raw_line in body.splitlines():
        line = raw_line.strip().rstrip(",")
        if not line:
            continue
        try:
            constraints.append(ast.literal_eval(line))
            continue
        except Exception:
            pass
        try:
            constraints.append(json.loads(line))
            continue
        except Exception:
            continue
    return constraints


def _constraint_name_args(item: Any) -> tuple[str, list[Any]] | None:
    """统一提取 list/dict 两种约束表示，供 schema 校验和 object name 查找复用。"""
    ctype = None
    args: Any = []
    if isinstance(item, dict):
        if ("type" in item) or ("name" in item):
            ctype = str(item.get("type", item.get("name", ""))).strip()
            args = item.get("args", item.get("value", []))
        elif len(item) == 1:
            k, v = next(iter(item.items()))
            ctype = str(k).strip()
            args = v
    elif isinstance(item, (list, tuple)) and len(item) > 0:
        ctype = str(item[0]).strip()
        args = list(item[1:])

    if not ctype:
        return None
    if not isinstance(args, (list, tuple)):
        args = [args]
    return ctype, list(args)


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except Exception:
        return False


def validate_executor_constraints(constraints: list[Any]) -> list[str]:
    """
    严格校验 Executor -> Solver 的约束接口。

    论文思想要求 Executor 输出"一个可解释的符号约束列表"，而不是任意脚本或松散文本。
    这里在进入 Blender solver 前检查核心 schema：恰好一个 ObjectName、至少一个
    CloseToPix、约束类型合法、关键参数类型合法。非法输出会被标记为 invalid。
    """
    errors: list[str] = []
    if not isinstance(constraints, list):
        return ["constraints must be a list"]

    object_count = 0
    close_count = 0
    for idx, item in enumerate(constraints):
        parsed = _constraint_name_args(item)
        if parsed is None:
            errors.append(f"constraint[{idx}] must be list/tuple/dict with a constraint name")
            continue
        ctype, args = parsed
        key = ctype.lower().replace("_", "")
        if key not in SUPPORTED_CONSTRAINTS:
            errors.append(f"constraint[{idx}] unsupported type: {ctype}")
            continue

        if key == "objectname":
            object_count += 1
            if len(args) < 1 or not str(args[0]).strip():
                errors.append(f"constraint[{idx}] ObjectName requires a non-empty object name")
        elif key == "closetopix":
            close_count += 1
            if len(args) < 2:
                errors.append(f"constraint[{idx}] CloseToPix requires anchor and [x,y]")
                continue
            if str(args[0]).lower() not in {"center", "down"}:
                errors.append(f"constraint[{idx}] CloseToPix anchor must be center or down")
            coord = args[1]
            if not isinstance(coord, (list, tuple)) or len(coord) < 2 or not _is_number(coord[0]) or not _is_number(coord[1]):
                errors.append(f"constraint[{idx}] CloseToPix coord must be numeric [x,y]")
            elif not (0.0 <= float(coord[0]) <= 1.0 and 0.0 <= float(coord[1]) <= 1.0):
                errors.append(f"constraint[{idx}] CloseToPix coord must be normalized to [0,1]")
        elif key == "contact":
            if len(args) < 2:
                errors.append(f"constraint[{idx}] Contact requires direction and plane name")
            else:
                if str(args[0]).lower() not in {"down", "side", "up"}:
                    errors.append(f"constraint[{idx}] Contact direction must be down/side/up")
                if not str(args[1]).strip():
                    errors.append(f"constraint[{idx}] Contact plane name must be non-empty")
        elif key == "nooverhang":
            if len(args) < 3:
                errors.append(f"constraint[{idx}] NoOverhang requires direction, plane name and mode")
            else:
                if str(args[0]).lower() != "down":
                    errors.append(f"constraint[{idx}] NoOverhang direction currently must be down")
                if not str(args[1]).strip():
                    errors.append(f"constraint[{idx}] NoOverhang plane name must be non-empty")
                if str(args[2]).lower() not in {"full_only", "center", "center_only"}:
                    errors.append(f"constraint[{idx}] NoOverhang mode must be full_only or center")
        elif key == "distance":
            if len(args) < 2 or not str(args[0]).strip() or not _is_number(args[1]):
                errors.append(f"constraint[{idx}] Distance requires other object name and numeric distance")
            elif float(args[1]) < 0:
                errors.append(f"constraint[{idx}] Distance must be non-negative")
        elif key in {"faceto", "backto"}:
            if len(args) < 1 or not str(args[0]).strip():
                errors.append(f"constraint[{idx}] {ctype} requires a non-empty target")
        elif key == "rotate":
            if len(args) < 1 or not _is_number(args[0]):
                errors.append(f"constraint[{idx}] Rotate requires numeric degrees")

    if object_count != 1:
        errors.append(f"constraints must contain exactly one ObjectName, got {object_count}")
    if close_count < 1:
        errors.append("constraints must contain at least one CloseToPix")
    return errors


def _parse_string_constraint(text: str) -> list[Any] | None:
    """
    将函数调用风格的约束字符串解析为列表格式。

    模型经常输出 "ObjectName(\"Lamp.001\")" 而非 ["ObjectName", "Lamp.001"]，
    因为 prompt 中约束库的展示格式就是函数调用风格。这里做兼容解析。
    """
    text = str(text).strip()
    m = re.match(r'^(\w+)\s*\(\s*(.*)\s*\)\s*$', text, re.DOTALL)
    if not m:
        return None
    ctype = m.group(1)
    args_str = m.group(2).strip()
    if not args_str:
        return [ctype]
    args = _tokenize_constraint_args(args_str)
    return [ctype] + args


def _tokenize_constraint_args(text: str) -> list[Any]:
    """将约束参数字符串按逗号分词，处理引号字符串、数组和数字。"""
    args: list[Any] = []
    i = 0
    n = len(text)
    while i < n:
        # 跳过空白和逗号
        while i < n and text[i] in (' ', '\t', '\n', ','):
            i += 1
        if i >= n:
            break
        ch = text[i]
        # 双引号字符串
        if ch == '"':
            j = i + 1
            chars: list[str] = []
            while j < n:
                if text[j] == '\\' and j + 1 < n:
                    chars.append(text[j + 1])
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    chars.append(text[j])
                    j += 1
            args.append(''.join(chars))
            i = j
        # 数组 [x, y]
        elif ch == '[':
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if text[j] == '[':
                    depth += 1
                elif text[j] == ']':
                    depth -= 1
                j += 1
            array_text = text[i:j]
            try:
                args.append(ast.literal_eval(array_text))
            except Exception:
                args.append(array_text)
            i = j
        # 数字或其他 token
        else:
            j = i
            while j < n and text[j] not in (',', ' ', '\t', '\n', ')'):
                j += 1
            token = text[i:j].strip()
            if token:
                try:
                    args.append(float(token) if ('.' in token or 'e' in token.lower()) else int(token))
                except ValueError:
                    args.append(token)
            i = j
    return args


def normalize_executor_constraints(constraints: list[Any]) -> list[Any]:
    """
    将模型可能输出的 dict/list/str 混合约束规范化为 solver 使用的列表形式。

    这一步不"修正"非法语义，只做格式归一，严格合法性仍由
    validate_executor_constraints 负责。
    """
    if not isinstance(constraints, list):
        return []
    out: list[Any] = []
    for item in constraints:
        # 兼容函数调用字符串格式：ObjectName("Lamp.001") → ["ObjectName", "Lamp.001"]
        if isinstance(item, str):
            string_parsed = _parse_string_constraint(item)
            if string_parsed is not None:
                item = string_parsed
            else:
                out.append(item)
                continue
        parsed = _constraint_name_args(item)
        if parsed is None:
            out.append(item)
            continue
        ctype, args = parsed
        key = ctype.lower().replace("_", "")
        name = CANONICAL_CONSTRAINT_NAMES.get(key, ctype)
        if key == "objectname" and args and isinstance(args[0], dict):
            payload = args[0]
            for field in ("name", "object", "object_name", "value", "target"):
                if field in payload:
                    args = [payload[field]]
                    break
        if key == "nooverhang" and len(args) >= 3 and str(args[2]).lower() == "center_only":
            args = list(args)
            args[2] = "center"
        out.append([name] + list(args))
    return out


def parse_executor_action(text: str) -> ExecutorAction:
    obj = _extract_json_obj(text)
    if obj is None:
        constraints = normalize_executor_constraints(parse_constraints_output(text))
        validation_errors = validate_executor_constraints(constraints) if constraints else []
        phase = "final_constraints" if constraints and not validation_errors else "invalid"
        return ExecutorAction(
            phase=phase,
            tool_calls=[],
            constraints=constraints,
            analysis=("Constraint validation failed: " + "; ".join(validation_errors)) if validation_errors else "",
            raw_text=text,
            validation_errors=validation_errors,
        )

    phase = str(obj.get("phase", "")).lower().strip()
    analysis = str(obj.get("analysis", "")).strip()
    constraints = obj.get("constraints")
    constraints = constraints if isinstance(constraints, list) else []
    constraints = normalize_executor_constraints(constraints)

    tool_calls_raw = obj.get("tool_calls")
    tool_calls: list[dict[str, Any]] = []
    if isinstance(tool_calls_raw, list):
        for item in tool_calls_raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            args = item.get("args")
            if not name:
                continue
            if not isinstance(args, dict):
                args = {}
            tool_calls.append({"name": name, "args": args})

    if phase not in {"tool_call", "final_constraints"}:
        if constraints:
            phase = "final_constraints"
        elif tool_calls:
            phase = "tool_call"
        else:
            phase = "invalid"

    if phase == "tool_call" and not tool_calls:
        phase = "invalid"
    if phase == "final_constraints" and not constraints:
        phase = "invalid"
    validation_errors = validate_executor_constraints(constraints) if phase == "final_constraints" else []
    if phase == "final_constraints" and validation_errors:
        phase = "invalid"
        analysis = (analysis + "\n" if analysis else "") + "Constraint validation failed: " + "; ".join(validation_errors)

    return ExecutorAction(
        phase=phase,
        tool_calls=tool_calls,
        constraints=constraints,
        analysis=analysis,
        raw_text=text,
        validation_errors=validation_errors,
    )


def parse_evaluator_output(text: str) -> EvaluatorResult:
    obj = _extract_json_obj(text)
    if obj is not None:
        verdict = str(obj.get("verdict", "fair")).lower().strip()
        rationale = _limit_words(str(obj.get("visual_exam", "")).strip(), 45)
        score = SCORE_MAP.get(verdict, 0)
        return EvaluatorResult(verdict=verdict, score=score, rationale=rationale, raw_text=text)

    # 兼容旧格式 fallback
    body = _extract_block(text, "[evaluation]", "[end of evaluation]") or text
    verdict = "fair"
    m = re.search(r"verdict\s*:\s*(excellent|good|fair|bad|terrible)", body, re.IGNORECASE)
    if m:
        verdict = m.group(1).lower()
    rationale = _limit_words(body.strip(), 45)
    score = SCORE_MAP.get(verdict, 0)
    return EvaluatorResult(verdict=verdict, score=score, rationale=rationale, raw_text=text)


def find_object_name_in_constraints(constraints: list[Any]) -> str | None:
    for item in constraints:
        parsed = _constraint_name_args(item)
        if parsed is None:
            continue
        ctype, args = parsed
        if ctype.lower().replace("_", "") == "objectname" and args:
            if isinstance(args[0], dict):
                for key in ("name", "object", "object_name", "value", "target"):
                    if key in args[0]:
                        return str(args[0][key])
            return str(args[0])
    return None
