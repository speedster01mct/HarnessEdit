"""Optional JSON constraints for structured requests; ordinary VLM serving stays independent."""
import json
from functools import lru_cache


def _structured_output_messages(messages, response_format):
    if response_format is None:
        return messages
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "json_object":
        instruction = "Return exactly one valid JSON object. Do not add markdown or text outside the JSON object."
    elif kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("json_schema response_format requires a schema object")
        instruction = ("Return exactly one JSON object matching this schema. Follow required fields, types, "
                       "enums, array limits, and additionalProperties exactly. Do not add markdown or text outside it.\n"
                       "JSON Schema: " + json.dumps(spec["schema"], ensure_ascii=False, separators=(",", ":")))
    else:
        raise ValueError("response_format type must be json_object or json_schema")
    messages = list(messages)
    if messages and messages[0]["role"] == "system":
        messages[0] = {**messages[0], "content": f"{messages[0]['content']}\n\n{instruction}"}
    else:
        messages.insert(0, {"role": "system", "content": instruction})
    return messages


@lru_cache(maxsize=2)
def _enforcer_tokenizer(tokenizer):
    from lmformatenforcer import TokenEnforcerTokenizerData
    # Use the tokenizer interface directly: the library's Transformers adapter
    # imports a tokenizer class whose location changed in Transformers 5.
    zero = tokenizer.encode("0", add_special_tokens=False)[-1]
    special = set(tokenizer.all_special_ids)
    tokens = []
    for index in range(len(tokenizer)):
        if index not in special:
            single = tokenizer.decode([index], clean_up_tokenization_spaces=False)
            after_zero = tokenizer.decode([zero, index], clean_up_tokenization_spaces=False)[1:]
            tokens.append((index, after_zero, len(after_zero) > len(single)))
    def decode(ids):
        return tokenizer.decode(ids, clean_up_tokenization_spaces=False).rstrip('\ufffd')
    return TokenEnforcerTokenizerData(tokens, decode, tokenizer.eos_token_id, False, len(tokenizer))


def _structured_prefix(tokenizer, response_format):
    from lmformatenforcer import JsonSchemaParser, TokenEnforcer
    schema = response_format.get("json_schema", {}).get("schema") if response_format["type"] == "json_schema" else {"type": "object"}
    enforcer = TokenEnforcer(_enforcer_tokenizer(tokenizer), JsonSchemaParser(schema))
    return lambda batch_id, tokens: enforcer.get_allowed_tokens(tokens.tolist()).allowed_tokens

