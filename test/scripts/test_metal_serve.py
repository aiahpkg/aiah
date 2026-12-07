import contextlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import threading
import tempfile
from http.client import HTTPConnection
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "metal_serve", ROOT / "scripts/boot/metal/serve.py"
)
metal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metal)


class FakeAdapter(metal.MetalAdapter):
    def __init__(self, output, prompt_size=10):
        super().__init__("unused", lambda op, payload: {})
        self.output = output
        self.prompt_size = prompt_size

    def prompt_tokens(self, messages, response_format=None, tools=None, tool_choice=None, parallel_tool_calls=True):
        return list(range(self.prompt_size))

    def generate(self, tokens, count, on_token=None, sampler=None, cancel_event=None,
                 reuse_checkpoint=0, save_checkpoint=0):
        self.requested_count = count
        self.sampler = sampler
        self.cache_plan = (reuse_checkpoint, save_checkpoint)
        result = [7, 8, 9, 1]
        generated = []
        for token in result:
            generated.append(token)
            if on_token and on_token(generated):
                break
        return generated

    def decode(self, tokens):
        self.decode_calls = getattr(self, "decode_calls", 0) + 1
        return self.output

    def tokenizer_request(self, op, payload):
        if op == "parse-chat":
            return {"message": {"content": self.output, "tool_calls": getattr(self, "tool_calls", [])}}
        return super().tokenizer_request(op, payload)


class SplitStopAdapter(FakeAdapter):
    def generate(self, tokens, count, on_token=None, sampler=None, cancel_event=None,
                 reuse_checkpoint=0, save_checkpoint=0):
        generated = []
        for token in [7, 8, 9, 10]:
            generated.append(token)
            if on_token and on_token(generated):
                break
        return generated

    def decode(self, tokens):
        return {1: "answer<", 2: "answer<EN", 3: "answer<END>tail", 4: "answer<END>tail"}[len(tokens)]


class SlowAdapter(FakeAdapter):
    def __init__(self):
        super().__init__("OK")
        self.started = threading.Event()
        self.cancelled = threading.Event()

    def generate(self, tokens, count, on_token=None, sampler=None, cancel_event=None,
                 reuse_checkpoint=0, save_checkpoint=0):
        self.started.set()
        if cancel_event is not None and cancel_event.wait(3):
            self.cancelled.set()
            raise metal.AdapterError("Client disconnected", 499, "client_cancelled")
        raise AssertionError("Expected the HTTP disconnect monitor to cancel generation")


class IncrementalToolAdapter(FakeAdapter):
    def __init__(self, invalid_final=False):
        super().__init__("")
        self.started = threading.Event()
        self.allow_finish = threading.Event()
        self.guest_finished = threading.Event()
        self.invalid_final = invalid_final

    def generate(self, tokens, count, on_token=None, sampler=None, cancel_event=None,
                 reuse_checkpoint=0, save_checkpoint=0):
        generated = [7]
        self.started.set()
        if on_token:
            on_token(generated)
        if not self.allow_finish.wait(3):
            raise AssertionError("The test must release the guest")
        generated.append(8)
        if on_token:
            on_token(generated)
        generated.append(1)
        if on_token:
            on_token(generated)
        self.guest_finished.set()
        return generated

    def decode(self, tokens):
        return '<|tool_call>call:read_file{path:"README.md"}<tool_call|>'

    def tokenizer_request(self, op, payload):
        if op == "parse-chat":
            call_name = "unknown_tool" if self.invalid_final and not payload.get("partial") else "read_file"
            arguments = '{"path":"REA' if payload.get("partial") and len(payload.get("tokens", [])) == 1 else '{"path":"README.md"}'
            return {"message": {"content": "", "tool_calls": [{
                "id": "native-id", "type": "function",
                "function": {"name": call_name, "arguments": arguments},
            }]}}
        return super().tokenizer_request(op, payload)


class IncrementalTextWithToolsAdapter(FakeAdapter):
    def __init__(self):
        super().__init__("Hello")
        self.started = threading.Event()
        self.allow_finish = threading.Event()
        self.guest_finished = threading.Event()

    def generate(self, tokens, count, on_token=None, sampler=None, cancel_event=None,
                 reuse_checkpoint=0, save_checkpoint=0):
        generated = [7]
        self.started.set()
        if on_token:
            on_token(generated)
        if not self.allow_finish.wait(3):
            raise AssertionError("The test must release the guest")
        generated.append(8)
        if on_token:
            on_token(generated)
        generated.append(1)
        if on_token:
            on_token(generated)
        self.guest_finished.set()
        return generated

    def tokenizer_request(self, op, payload):
        if op == "parse-chat":
            content = ""
            if payload.get("partial"):
                content = "Hel" if len(payload.get("tokens", [])) == 1 else "Hello"
            else:
                content = "Hello"
            return {"message": {"content": content}}
        return super().tokenizer_request(op, payload)


class MetalAdapterTests(unittest.TestCase):
    def test_max_context_prefix_checkpoint_fits_guest_high_ram_alias(self):
        model_bytes = 3525956768
        high_ram_bytes = metal.CACHE_ALIAS_BYTES
        required = (
            metal.CONTEXT * 1024 * 2 * 8 * 2
            + metal.LOCAL_CHECKPOINT_BYTES * 2
        )
        marker_offset = metal.checkpoint_marker_offset(model_bytes)
        self.assertEqual(
            metal.cache_capacity(model_bytes),
            metal.CACHE_ALIAS_BYTES - metal.PAGE_BYTES,
        )
        self.assertLessEqual(required, metal.cache_capacity(model_bytes))
        self.assertLess(marker_offset, high_ram_bytes)

    def test_max_context_cache_is_disabled_when_aligned_model_end_does_not_fit(self):
        model_bytes = 3525956768
        self.assertGreater(metal.cache_capacity(model_bytes), 0)
        self.assertEqual(metal.cache_capacity(model_bytes), metal.CACHE_ALIAS_BYTES - metal.PAGE_BYTES)

    def test_prefix_cache_falls_back_when_checkpoint_will_not_fit(self):
        adapter = FakeAdapter("OK")
        adapter.high_ram_path = "/private/job-high-ram"
        adapter.prefix_cache_enabled = False
        adapter.prefix_cache = {"checkpoint": 128, "tokens": list(range(128))}
        self.assertEqual(adapter._prefix_plan(list(range(256))), (0, 0))
        self.assertIsNone(adapter.prefix_cache)

    def test_prefix_checkpoint_reuses_only_matching_tokens_and_invalidates_failures(self):
        class PrefixAdapter(FakeAdapter):
            def __init__(self):
                super().__init__("continued")
                self.context = 1024
                self.high_ram_path = "/private/job-high-ram"
                self.prefix_cache_enabled = True
                self.cache_tokens = []
                self.tokens = list(range(256))
                self.path = tempfile.NamedTemporaryFile(delete=False)
                self.path.write(b"model")
                self.path.close()
                self.model_path = self.path.name
                self.prefix_model_identity = self._model_identity(self.model_path)

            def prompt_tokens(self, *args, **kwargs):
                return self.tokens

            def generate(self, tokens, count, on_token=None, sampler=None, cancel_event=None,
                         reuse_checkpoint=0, save_checkpoint=0):
                self.cache_tokens.append((reuse_checkpoint, save_checkpoint))
                self.cache_plan = (reuse_checkpoint, save_checkpoint)
                self.prefill_suffix_tokens = len(tokens) - reuse_checkpoint
                if getattr(self, "fail_generation", False):
                    raise metal.AdapterError("simulated guest failure", 502, "guest_error")
                return [7, 8, 9, 1]

        adapter = PrefixAdapter()
        try:
            body = {"messages": [{"role": "user", "content": "ignored"}], "max_tokens": 4}
            cold = adapter.completion(body)
            self.assertEqual(cold[0], "continued")
            self.assertEqual(adapter.cache_plan, (0, 240))
            self.assertEqual(adapter.prefix_cache["tokens"], list(range(240)))

            adapter.tokens = list(range(240)) + list(range(1000, 1144))
            continued = adapter.completion(body)
            self.assertEqual((continued[0], continued[2:]), (cold[0], cold[2:]))
            self.assertEqual(adapter.cache_plan, (240, 368))
            self.assertEqual(adapter.prefill_suffix_tokens, 144)

            adapter.tokens[17] = 9999
            adapter.completion(body)
            self.assertEqual(adapter.cache_plan, (0, 368))

            adapter.fail_generation = True
            with self.assertRaisesRegex(metal.AdapterError, "simulated guest failure"):
                adapter.completion(body)
            self.assertIsNone(adapter.prefix_cache)
        finally:
            import os
            os.unlink(adapter.model_path)

    def test_cancelled_prefill_reuses_only_the_acknowledged_complete_snapshot(self):
        adapter = FakeAdapter("OK")
        tokens = list(range(3201))
        with tempfile.NamedTemporaryFile() as model, tempfile.TemporaryFile() as ram:
            adapter.model_path = model.name
            adapter.prefix_model_identity = adapter._model_identity(model.name)
            adapter.high_ram_path = "job-private"
            adapter.high_ram_fd = ram.fileno()
            adapter.checkpoint_marker_offset = 16
            adapter.prefix_cache_enabled = True

            def cancel(*args, **kwargs):
                reused, target = adapter._prefix_plan(tokens)
                self.assertEqual(reused, 0)
                adapter._confirm_cancelled_prefix(1024, target)
                raise metal.AdapterError("Client disconnected", 499, "client_cancelled")

            adapter._completion = cancel
            for marker in (0, 2048, 1024):
                ram.seek(adapter.checkpoint_marker_offset)
                ram.write(marker.to_bytes(4, "little"))
                ram.flush()
                with self.assertRaisesRegex(metal.AdapterError, "Client disconnected"):
                    adapter.completion({})
                if marker == 1024:
                    self.assertEqual(adapter.prefix_cache["tokens"], tokens[:1024])
                    self.assertEqual(adapter._prefix_plan(tokens)[0], 1024)
                    self.assertEqual(adapter._prefix_plan([99, *tokens[1:]])[0], 0)
                else:
                    self.assertIsNone(adapter.prefix_cache)
            adapter.high_ram_fd = None

    def test_aborted_request_invalidates_prefix_checkpoint(self):
        adapter = FakeAdapter("OK")
        adapter.prefix_cache = {"checkpoint": 128, "tokens": list(range(128))}
        disconnected = threading.Event()
        disconnected.set()
        with self.assertRaisesRegex(metal.AdapterError, "Client disconnected"):
            adapter.completion({"messages": [{"role": "user", "content": "x"}]}, cancel_event=disconnected)
        self.assertIsNone(adapter.prefix_cache)

    def test_count_and_generation_render_one_system_message_with_special_tokens(self):
        messages = [{"role": "system", "content": "Review changes."}, {"role": "user", "content": "diff"}]
        fmt = {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}
        calls = []
        def tokenizer(op, payload):
            calls.append((op, payload))
            return {"prompt": "rendered"} if op == "apply-template" else {"tokens": [2, 3]}
        adapter = metal.MetalAdapter("unused", tokenizer)
        self.assertEqual(adapter.prompt_tokens(messages, fmt), [2, 3])
        prepared = calls[0][1]["messages"]
        self.assertEqual([m["role"] for m in prepared], ["system", "user"])
        self.assertIn("JSON Schema:", prepared[0]["content"])
        self.assertEqual(messages[0]["content"], "Review changes.")
        self.assertEqual(calls[1], ("prompt-tokens", {}))

    def test_stream_reports_unsupported_options_before_sending_success(self):
        with metal.create_server(FakeAdapter("OK"), "127.0.0.1", 0) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            try:
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                base = {"messages": [{"role": "user", "content": "hello"}], "stream": True}
                for extra, status in [({"best_of": 2}, 400), ({}, 200)]:
                    client.request("POST", "/v1/chat/completions", json.dumps({**base, **extra}))
                    response = client.getresponse()
                    self.assertEqual(response.status, status)
                    body = response.read()
                    if status == 200:
                        self.assertIn(b'"content":"OK"', body)
                        self.assertIn(b'data: [DONE]', body)
                    else:
                        self.assertEqual(json.loads(body)["error"]["type"], "invalid_request_error")
                client.close()
            finally:
                server.shutdown()
                worker.join()

    def test_client_model_alias_is_echoed_for_single_loaded_model(self):
        with metal.create_server(FakeAdapter("OK"), "127.0.0.1", 0) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            try:
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                client.request("POST", "/v1/chat/completions", json.dumps({
                    "model": "openai/gpt-4.1", "messages": [{"role": "user", "content": "hello"}],
                }))
                payload = json.loads(client.getresponse().read())
                self.assertEqual(payload["model"], "openai/gpt-4.1")
                client.close()
            finally:
                server.shutdown()
                worker.join()

    def test_json_schema_review_is_validated_before_success(self):
        schema = {
            "type": "json_schema",
            "json_schema": {
                "strict": True,
                "schema": {
                    "oneOf": [
                        {"type": "object", "required": ["verdict", "explanation"],
                         "properties": {"verdict": {"const": "regression"}, "explanation": {"type": "string", "maxLength": 12}},
                         "additionalProperties": False},
                        {"type": "object", "required": ["verdict"],
                         "properties": {"verdict": {"enum": ["no finding", "unknown"]}, "ignored": {}},
                         "additionalProperties": False},
                    ]
                },
            },
        }
        adapter = FakeAdapter('{"verdict":"regression","explanation":"valid"}')
        result = adapter.completion({"messages": [{"role": "user", "content": "review"}],
                                     "max_tokens": 20, "top_k": 1, "response_format": schema})
        self.assertEqual(result[3]["verdict"], "regression")
        self.assertEqual(adapter.requested_count, 20)

        chunks = []
        streamed = FakeAdapter('{"verdict":"regression","explanation":"valid"}')
        streamed.completion(
            {"messages": [{"role": "user", "content": "review"}], "max_tokens": 20,
             "response_format": schema}, chunks.append)
        self.assertEqual(chunks, [])
        self.assertEqual(streamed.decode_calls, 1)

    def test_schema_mismatch_fails_closed(self):
        adapter = FakeAdapter('{"verdict":"regression","extra":true}')
        with self.assertRaisesRegex(metal.AdapterError, "does not match"):
            adapter.completion({"messages": [{"role": "user", "content": "review"}],
                                "max_tokens": 20,
                                "response_format": {"type": "json_schema", "json_schema": {"schema": {
                                    "type": "object", "required": ["verdict"],
                                    "properties": {"verdict": {"const": "regression"}},
                                    "additionalProperties": False,
                                }}}})

    def test_incomplete_utf8_output_fails_closed(self):
        adapter = FakeAdapter('{"verdict":"unknown"}\ufffd')
        with self.assertRaisesRegex(metal.AdapterError, "incomplete UTF-8"):
            adapter.completion({"messages": [{"role": "user", "content": "review"}],
                                "max_tokens": 20})

    def test_rejects_output_window_overrun_and_unknown_decoding(self):
        adapter = FakeAdapter("{}", prompt_size=120)
        adapter.context = 128
        args = {"messages": [{"role": "user", "content": "review"}], "max_tokens": 10}
        with self.assertRaisesRegex(metal.AdapterError, "9 tokens remain"):
            adapter.completion(args)
        overlong = FakeAdapter("OK", prompt_size=130)
        overlong.context = 128
        with self.assertRaisesRegex(metal.AdapterError, "Prompt uses 130 tokens.*leaves 0 tokens") as error:
            overlong.completion({"messages": [{"role": "user", "content": "long"}]})
        self.assertEqual(error.exception.code, "context_length_exceeded")
        with self.assertRaisesRegex(metal.AdapterError, "Unsupported option"):
            adapter.completion({**args, "best_of": 2})

    def test_schema_subset_fails_closed_on_unsupported_or_ambiguous_rules(self):
        self.assertFalse(metal.schema_supported({"type": "object", "patternProperties": {}}))
        self.assertFalse(metal.schema_supported({"oneOf": [{"type": "string"}], "type": "object"}))
        self.assertFalse(metal.schema_supported({"type": "string", "maxLength": "short"}))
        self.assertFalse(metal.schema_supported({"required": ["name"]}))
        self.assertFalse(metal.schema_supported({"properties": {"name": {}}}))
        self.assertFalse(metal.schema_supported({"maxLength": 5}))
        self.assertFalse(metal.schema_supported({"items": {"type": "string"}}))
        self.assertTrue(metal.schema_supported({"type": "object", "properties": {"path": {"type": "string", "format": "path", "pattern": "^src/"}}}))
        self.assertFalse(metal.validate_schema({"path": "README.md"}, {"type": "object", "properties": {"path": {"type": "string", "pattern": "^src/"}}}))
        self.assertTrue(metal.validate_schema({"path": "src/main.py"}, {"type": "object", "properties": {"path": {"type": "string", "pattern": "^src/"}}}))

    def test_schema_validates_schema_valued_additional_properties_and_json_types(self):
        schema = {"type": "object", "additionalProperties": {"type": "string", "maxLength": 2}}
        self.assertTrue(metal.validate_schema({"x": "ok"}, schema))
        self.assertFalse(metal.validate_schema({"x": "long"}, schema))
        self.assertFalse(metal.validate_schema({"x": 2}, schema))
        self.assertFalse(metal.validate_schema(True, {"const": 1}))
        self.assertFalse(metal.validate_schema(True, {"enum": [1]}))

    def test_opencode_tool_exclusive_numeric_bounds(self):
        for kind in ("integer", "number"):
            schema = {"type": "object", "properties": {
                "limit": {"type": kind, "exclusiveMinimum": 0, "exclusiveMaximum": 2}}}
            self.assertTrue(metal.schema_supported(schema))
            for value in (0, 2, True, float("nan")):
                self.assertFalse(metal.validate_schema({"limit": value}, schema))
            self.assertTrue(metal.validate_schema({"limit": 1}, schema))
            self.assertTrue(metal.validate_schema({"limit": 1.0}, schema))
            self.assertEqual(metal.validate_schema({"limit": 0.5}, schema), kind == "number")
        for bound in (True, "0", float("inf")):
            self.assertFalse(metal.schema_supported({"type": "integer", "exclusiveMinimum": bound}))

    def test_tokenizer_interface_is_persistent_operation_based(self):
        calls = []
        adapter = metal.MetalAdapter("unused", lambda op, payload: calls.append((op, payload)) or {"tokens": [1]})
        adapter.tokenizer_request("tokenize", {"content": "x"})
        self.assertEqual(calls, [("tokenize", {"content": "x"})])

    def test_tool_call_returns_openai_tool_calls_and_stream_deltas(self):
        tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {
            "type": "object", "properties": {"path": {"type": "string", "description": "Path"}}, "required": ["path"], "additionalProperties": False,
        }}}]
        adapter = FakeAdapter("")
        adapter.tool_calls = [{"id": "call-native-1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "README.md"}}}]
        body = {"messages": [{"role": "user", "content": "Read README.md"}], "tools": tools}
        result = adapter.completion(body)
        self.assertEqual(result[4], "tool_calls")
        with metal.create_server(adapter, "127.0.0.1", 0) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            try:
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                client.request("POST", "/v1/chat/completions", json.dumps(body))
                response = client.getresponse()
                payload = json.loads(response.read())
                self.assertEqual(payload["choices"][0]["finish_reason"], "tool_calls")
                self.assertEqual(payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read_file")
                client.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True}))
                streamed = client.getresponse().read().decode()
                self.assertIn('"finish_reason":"tool_calls"', streamed)
                self.assertIn('"arguments":"{\\"path\\":\\"README.md\\"}"', streamed)
                client.close()
            finally:
                server.shutdown()
                worker.join()

    def test_non_strict_tool_schema_mismatch_is_returned_but_strict_mismatch_fails(self):
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}},
            "required": ["path"], "additionalProperties": False,
        }}}]
        for strict, expected_status in ((None, 200), (False, 200), (True, 502)):
            adapter = FakeAdapter("")
            adapter.tool_calls = [{"id": "call-native-1", "type": "function", "function": {
                "name": "read_file", "arguments": "{}",
            }}]
            function = dict(tools[0]["function"])
            if strict is not None:
                function["strict"] = strict
            body = {"messages": [{"role": "user", "content": "Read a file"}],
                    "tools": [{"type": "function", "function": function}], "max_tokens": 20}
            with metal.create_server(adapter, "127.0.0.1", 0) as server:
                worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                worker.start()
                try:
                    client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                    client.request("POST", "/v1/chat/completions", json.dumps(body))
                    response = client.getresponse()
                    payload = json.loads(response.read())
                    self.assertEqual(response.status, expected_status)
                    if expected_status == 200:
                        self.assertEqual(payload["choices"][0]["finish_reason"], "tool_calls")
                        self.assertEqual(payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{}")
                    else:
                        self.assertEqual(payload["error"]["type"], "invalid_model_output")
                    client.close()
                finally:
                    server.shutdown()
                    worker.join()

    def test_tool_strict_must_be_boolean(self):
        with self.assertRaises(metal.AdapterError):
            metal.MetalAdapter.normalize_tools([{"type": "function", "function": {
                "name": "read_file", "strict": "true", "parameters": {"type": "object"},
            }}])

    def test_tool_name_streams_before_guest_finishes_and_invalid_final_has_no_success(self):
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}},
            "required": ["path"], "additionalProperties": False,
        }}}]
        for invalid in (False, True):
            adapter = IncrementalToolAdapter(invalid_final=invalid)
            with metal.create_server(adapter, "127.0.0.1", 0) as server:
                worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                worker.start()
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                try:
                    client.request("POST", "/v1/chat/completions", json.dumps({
                        "messages": [{"role": "user", "content": "Read README.md"}],
                        "tools": tools, "stream": True, "max_tokens": 20,
                    }))
                    response = client.getresponse()
                    first_event = response.readline().decode().strip()
                    while not first_event.startswith("data: {"):
                        first_event = response.readline().decode().strip()
                    role_chunk = json.loads(first_event[6:])
                    self.assertEqual(role_chunk["choices"][0]["delta"]["role"], "assistant")
                    response.readline()
                    tool_event = response.readline().decode().strip()
                    tool_chunk = json.loads(tool_event[6:])
                    delta = tool_chunk["choices"][0]["delta"]["tool_calls"][0]
                    self.assertEqual(delta["function"]["name"], "read_file")
                    self.assertEqual(delta["function"]["arguments"], '{"path":"REA')
                    self.assertTrue(adapter.started.is_set())
                    self.assertFalse(adapter.guest_finished.is_set())
                    adapter.allow_finish.set()
                    rest = response.read().decode()
                    self.assertNotIn("<|tool_call>", rest)
                    if invalid:
                        self.assertIn('"error"', rest)
                        self.assertNotIn("[DONE]", rest)
                    else:
                        self.assertIn('"finish_reason":"tool_calls"', rest)
                        self.assertIn("[DONE]", rest)
                finally:
                    client.close()
                    adapter.allow_finish.set()
                    server.shutdown()
                    worker.join()

    def test_plain_text_streams_before_guest_finishes_when_optional_tools_are_advertised(self):
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}},
        }}}]
        adapter = IncrementalTextWithToolsAdapter()
        with metal.create_server(adapter, "127.0.0.1", 0) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                client.request("POST", "/v1/chat/completions", json.dumps({
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "tools": tools, "stream": True, "max_tokens": 20,
                }))
                response = client.getresponse()
                role_event = response.readline().decode().strip()
                while not role_event.startswith("data: {"):
                    role_event = response.readline().decode().strip()
                self.assertEqual(json.loads(role_event[6:])["choices"][0]["delta"]["role"], "assistant")
                response.readline()
                text_event = response.readline().decode().strip()
                text_chunk = json.loads(text_event[6:])
                self.assertEqual(text_chunk["choices"][0]["delta"]["content"], "Hel")
                self.assertTrue(adapter.started.is_set())
                self.assertFalse(adapter.guest_finished.is_set())
                adapter.allow_finish.set()
                rest = response.read().decode()
                chunks = [
                    json.loads(line[6:])
                    for line in (text_event + "\n" + rest).splitlines()
                    if line.startswith("data: {")
                ]
                content = "".join(
                    chunk["choices"][0]["delta"].get("content", "")
                    for chunk in chunks
                )
                self.assertEqual(content, "Hello")
                self.assertEqual(content.count("Hello"), 1)
                self.assertIn('"finish_reason":"stop"', rest)
                self.assertIn("[DONE]", rest)
            finally:
                client.close()
                adapter.allow_finish.set()
                server.shutdown()
                worker.join()

    def test_tool_history_is_preserved_for_native_template_and_named_tool_choice(self):
        calls = []
        def tokenizer(op, payload):
            calls.append((op, payload))
            return {"prompt": "rendered"} if op == "apply-template" else {"tokens": [1]}
        adapter = metal.MetalAdapter("unused", tokenizer)
        tools = [
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}},
        ]
        messages = [
            {"role": "system", "content": "Use tools carefully."},
            {"role": "user", "content": "Read the file."},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"README.md\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "file contents"},
            {"role": "user", "content": "Summarize it."},
        ]
        adapter.prompt_tokens(messages, tools=tools, tool_choice="read_file", parallel_tool_calls=False)
        request = calls[0][1]
        self.assertEqual([message["role"] for message in request["messages"]], ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(request["messages"][3]["tool_call_id"], "call_1")
        self.assertEqual([tool["function"]["name"] for tool in request["tools"]], ["read_file"])
        self.assertEqual(request["tool_choice"], "required")
        self.assertFalse(request["parallel_tool_calls"])

    def test_non_greedy_sampler_options_are_forwarded(self):
        adapter = FakeAdapter("OK")
        adapter.completion({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 20,
                            "temperature": 0.8, "top_p": 0.9, "seed": 17,
                            "presence_penalty": 0.2, "frequency_penalty": 0.1})
        self.assertEqual(adapter.sampler, {"temperature": 0.8, "top_p": 0.9, "top_k": 40,
                                           "presence_penalty": 0.2, "frequency_penalty": 0.1, "seed": 17,
                                           "prompt_tokens": list(range(10))})

    def test_text_response_format_behaves_like_plain_text(self):
        adapter = FakeAdapter("plain answer")
        result = adapter.completion({"messages": [{"role": "user", "content": "hello"}],
                                     "max_tokens": 20, "response_format": {"type": "text"}})
        self.assertEqual(result[0], "plain answer")
        self.assertEqual(adapter.sampler, None)

    def test_stop_sequence_split_across_tokens_is_hidden_from_stream_and_usage(self):
        adapter = SplitStopAdapter("")
        chunks = []
        result = adapter.completion({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 20,
                                     "stop": "<END>"}, chunks.append)
        self.assertEqual(result[0], "answer")
        self.assertEqual(result[2], 3)
        self.assertEqual("".join(chunks), "answer")
        self.assertEqual(result[4], "stop")
        with metal.create_server(SplitStopAdapter(""), "127.0.0.1", 0) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            try:
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                client.request("POST", "/v1/chat/completions", json.dumps({
                    "messages": [{"role": "user", "content": "hello"}], "max_tokens": 20,
                    "stream": True, "stop": "<END>", "stream_options": {"include_usage": True},
                }))
                streamed = client.getresponse().read().decode()
                frames = [json.loads(line[6:]) for line in streamed.splitlines() if line.startswith("data: {")]
                emitted = "".join(frame.get("choices", [{}])[0].get("delta", {}).get("content", "") for frame in frames if frame.get("choices"))
                self.assertEqual(emitted, "answer")
                self.assertNotIn("<END>", streamed)
                self.assertEqual(
                    frames[-1]["usage"],
                    {
                        "prompt_tokens": 10,
                        "completion_tokens": 3,
                        "total_tokens": 13,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                )
                client.close()
            finally:
                server.shutdown()
                worker.join()

    def test_client_disconnect_cancels_buffered_json_and_tool_generations(self):
        extras = [
            {"response_format": {"type": "json_object"}},
            {"tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]},
        ]
        for extra in extras:
            adapter = SlowAdapter()
            with metal.create_server(adapter, "127.0.0.1", 0) as server:
                worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                worker.start()
                try:
                    client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                    client.request("POST", "/v1/chat/completions", json.dumps({
                        "messages": [{"role": "user", "content": "do work"}],
                        "max_tokens": 20, "stream": True, **extra,
                    }))
                    self.assertTrue(adapter.started.wait(1))
                    client.close()
                    self.assertTrue(adapter.cancelled.wait(2))
                finally:
                    server.shutdown()
                    worker.join()

    def test_llama_server_route_aliases(self):
        with metal.create_server(FakeAdapter("OK"), "127.0.0.1", 0) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            try:
                for path in ("/v1/health", "/ready", "/v1/ready"):
                    client.request("GET", path)
                    response = client.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertEqual(json.loads(response.read()), {"status": "ok"})

                client.request("GET", "/v1/models")
                v1_models_response = client.getresponse()
                self.assertEqual(v1_models_response.status, 200)
                v1_models_payload = json.loads(v1_models_response.read())
                self.assertEqual(v1_models_payload["object"], "list")
                self.assertIsInstance(v1_models_payload["data"], list)

                client.request("GET", "/models")
                models_response = client.getresponse()
                self.assertEqual(models_response.status, 200)
                self.assertEqual(json.loads(models_response.read()), v1_models_payload)

                request_body = json.dumps({"messages": [{"role": "user", "content": "hello"}]})
                client.request("POST", "/chat/completions/input_tokens", request_body)
                input_tokens_response = client.getresponse()
                self.assertEqual(input_tokens_response.status, 200)
                self.assertEqual(json.loads(input_tokens_response.read()), {"input_tokens": 10})

                client.request("POST", "/chat/completions", request_body)
                chat_response = client.getresponse()
                self.assertEqual(chat_response.status, 200)
                chat_payload = json.loads(chat_response.read())
                self.assertEqual(chat_payload["object"], "chat.completion")
                self.assertEqual(chat_payload["choices"][0]["message"], {"role": "assistant", "content": "OK"})
                self.assertEqual(chat_payload["choices"][0]["finish_reason"], "stop")
            finally:
                client.close()
                server.shutdown()
                worker.join()

    def test_content_part_arrays_cache_prompt_harmless_fields_and_cached_tokens(self):
        calls = []
        def tokenizer(op, payload):
            calls.append((op, payload))
            return {"prompt": "rendered"} if op == "apply-template" else {"tokens": list(range(256))}

        adapter = metal.MetalAdapter("unused", tokenizer)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "Be "}, {"type": "text", "text": "concise."}]},
            {"role": "user", "content": [{"type": "text", "text": "Check "}, {"type": "text", "text": "status."}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_status", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "ok"}]},
        ]
        adapter.prompt_tokens(messages)
        prepared = calls[0][1]["messages"]
        self.assertEqual([m["content"] for m in prepared], ["Be concise.", "Check status.", None, "ok"])

        for bad_content in (
            [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
            [{"type": "text", "text": 123}],
            42,
        ):
            with self.assertRaisesRegex(metal.AdapterError, "message content must be text"):
                adapter.prompt_tokens([{"role": "user", "content": bad_content}])

        class CachedFakeAdapter(FakeAdapter):
            def __init__(self):
                super().__init__("OK")
                self.context = 1024
                self.high_ram_path = "/private/job-high-ram"
                self.prefix_cache_enabled = True
                self.tokens = list(range(256))
                self.path = tempfile.NamedTemporaryFile(delete=False)
                self.path.write(b"model")
                self.path.close()
                self.model_path = self.path.name
                self.prefix_model_identity = self._model_identity(self.model_path)

            def prompt_tokens(self, *args, **kwargs):
                return self.tokens

        cached_adapter = CachedFakeAdapter()
        try:
            with self.assertRaisesRegex(metal.AdapterError, "cache_prompt must be a boolean"):
                cached_adapter.completion({"messages": [{"role": "user", "content": "hi"}], "cache_prompt": "false"})

            with metal.create_server(cached_adapter, "127.0.0.1", 0) as server:
                worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                worker.start()
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                try:
                    harmless = {
                        "slot_id": 0,
                        "metadata": {"trace": "abc"},
                        "store": False,
                        "reasoning_effort": "low",
                        "service_tier": "default",
                    }
                    # Prime prefix cache (cold run -> 0 cached tokens, saves checkpoint at 240).
                    client.request("POST", "/v1/chat/completions", json.dumps({
                        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
                        "max_tokens": 8,
                        **harmless,
                    }))
                    cold_res = client.getresponse()
                    self.assertEqual(cold_res.status, 200)
                    cold_payload = json.loads(cold_res.read())
                    self.assertEqual(cold_payload["usage"]["prompt_tokens_details"], {"cached_tokens": 0})
                    self.assertEqual(cached_adapter.cache_plan, (0, 240))

                    # Second run reuses 240 cached tokens in non-streaming usage.
                    client.request("POST", "/v1/chat/completions", json.dumps({
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 8,
                        **harmless,
                    }))
                    warm_res = client.getresponse()
                    self.assertEqual(warm_res.status, 200)
                    warm_payload = json.loads(warm_res.read())
                    self.assertEqual(warm_payload["usage"]["prompt_tokens_details"], {"cached_tokens": 240})
                    self.assertEqual(cached_adapter.cache_plan, (240, 240))

                    # Streaming with include_usage also reports cached_tokens.
                    client.request("POST", "/v1/chat/completions", json.dumps({
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 8,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        **harmless,
                    }))
                    stream_res = client.getresponse()
                    self.assertEqual(stream_res.status, 200)
                    stream_body = stream_res.read().decode()
                    frames = [json.loads(line[6:]) for line in stream_body.splitlines() if line.startswith("data: {")]
                    self.assertEqual(frames[-1]["usage"]["prompt_tokens_details"], {"cached_tokens": 240})

                    # cache_prompt: False bypasses _prefix_plan and reports 0 cached tokens.
                    client.request("POST", "/v1/chat/completions", json.dumps({
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 8,
                        "cache_prompt": False,
                        **harmless,
                    }))
                    nocache_res = client.getresponse()
                    self.assertEqual(nocache_res.status, 200)
                    nocache_payload = json.loads(nocache_res.read())
                    self.assertEqual(nocache_payload["usage"]["prompt_tokens_details"], {"cached_tokens": 0})
                    self.assertEqual(cached_adapter.cache_plan, (0, 0))
                    self.assertIsNone(cached_adapter.prefix_pending)
                finally:
                    client.close()
                    server.shutdown()
                    worker.join()
        finally:
            import os
            os.unlink(cached_adapter.model_path)

    def test_bounded_lock_wait_succeeds_before_timeout_and_returns_503_after(self):
        adapter = FakeAdapter("OK")
        adapter.lock_timeout = 0.05
        adapter.transaction_lock.acquire()
        releaser = threading.Timer(0.01, adapter.transaction_lock.release)
        releaser.start()
        try:
            result = adapter.completion({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
            self.assertEqual(result[0], "OK")
        finally:
            releaser.cancel()

        adapter.transaction_lock.acquire()
        try:
            with self.assertRaises(metal.AdapterError) as err:
                adapter.completion({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
            self.assertEqual(err.exception.status, 503)
            self.assertEqual(err.exception.code, "server_busy")
        finally:
            adapter.transaction_lock.release()

    def test_metal_generation_telemetry_records_vcpus_and_isa(self):
        adapter = metal.MetalAdapter("unused", lambda op, payload: {})
        for stdout_lines, expected_vcpus, expected_isa in (
            (["Gemma weights ready\n", "SMP workers ready: 4\n", "ISA: avx512-vnni\n", "token 7\n"], 4, "avx512-vnni"),
            (["Gemma weights ready\n", "SMP unavailable; using one CPU\n", "ISA: avx2-f16c\n", "token 7\n"], 1, "avx2-f16c"),
        ):
            fake_process = mock.MagicMock()
            fake_process.pid = 99999
            fake_process.stdin = io.StringIO()
            fake_process.stdout = iter(stdout_lines)
            fake_process.poll.return_value = 0
            fake_process.wait.return_value = 0
            captured = io.StringIO()
            with mock.patch.object(metal.subprocess, "Popen", return_value=fake_process), \
                 contextlib.redirect_stdout(captured):
                result = adapter.generate([1, 2], 1)
            self.assertEqual(result, [7])
            telemetry_lines = [
                line for line in captured.getvalue().splitlines()
                if line.startswith("metal-generation ")
            ]
            self.assertEqual(len(telemetry_lines), 1)
            payload = json.loads(telemetry_lines[0].removeprefix("metal-generation "))
            self.assertEqual(payload["vcpus"], expected_vcpus)
            self.assertEqual(payload["isa"], expected_isa)
            self.assertNotIn("profile", payload)

    def test_metal_generation_telemetry_parses_profile(self):
        adapter = metal.MetalAdapter("unused", lambda op, payload: {})
        fake_process = mock.MagicMock()
        fake_process.pid = 99999
        fake_process.stdin = io.StringIO()
        fake_process.stdout = iter([
            "Gemma weights ready\n",
            "SMP workers ready: 4\n",
            "ISA: avx512-vnni\n",
            "PROFILE: matvec=521 global=284 local=92 prep=43 gelu=31 norm=18\n",
            "token 7\n",
        ])
        fake_process.poll.return_value = 0
        fake_process.wait.return_value = 0
        captured = io.StringIO()
        with mock.patch.object(metal.subprocess, "Popen", return_value=fake_process), \
             contextlib.redirect_stdout(captured):
            result = adapter.generate([1, 2], 1)
        self.assertEqual(result, [7])
        telemetry_lines = [
            line for line in captured.getvalue().splitlines()
            if line.startswith("metal-generation ")
        ]
        self.assertEqual(len(telemetry_lines), 1)
        payload = json.loads(telemetry_lines[0].removeprefix("metal-generation "))
        self.assertEqual(
            payload["profile"],
            {
                "matvec": 52.1,
                "global": 28.4,
                "local": 9.2,
                "prep": 4.3,
                "gelu": 3.1,
                "norm": 1.8,
            },
        )

    def test_prefix_cache_state_machine_transitions_and_illegal_guards(self):
        machine = metal.PrefixCacheMachine()
        self.assertIs(machine.state, metal.PrefixCacheState.EMPTY)

        # Illegal transitions from EMPTY
        with self.assertRaises(metal.StateTransitionError):
            machine.commit(4096, ("m",), "abi")
        with self.assertRaises(metal.StateTransitionError):
            machine.confirm_cancelled(128)
        self.assertIs(machine.state, metal.PrefixCacheState.EMPTY)

        # EMPTY -> EMPTY (invalidate)
        machine.invalidate()
        self.assertIs(machine.state, metal.PrefixCacheState.EMPTY)

        # EMPTY -> IN_FLIGHT -> READY
        machine.plan(list(range(256)), save=128, reuse=0)
        self.assertIs(machine.state, metal.PrefixCacheState.IN_FLIGHT)
        with self.assertRaises(metal.StateTransitionError):
            machine.plan(list(range(256)), save=128, reuse=0)
        machine.commit(4096, ("m",), "abi")
        self.assertIs(machine.state, metal.PrefixCacheState.READY)
        self.assertEqual(machine.cache["checkpoint"], 128)

        # Illegal transitions from READY
        with self.assertRaises(metal.StateTransitionError):
            machine.commit(4096, ("m",), "abi")
        with self.assertRaises(metal.StateTransitionError):
            machine.confirm_cancelled(128)
        self.assertIs(machine.state, metal.PrefixCacheState.READY)

        # READY -> IN_FLIGHT -> EMPTY (commit with checkpoint == 0)
        machine.plan(list(range(64)), save=0, reuse=0)
        self.assertIs(machine.state, metal.PrefixCacheState.IN_FLIGHT)
        machine.commit(4096, ("m",), "abi")
        self.assertIs(machine.state, metal.PrefixCacheState.EMPTY)
        self.assertIsNone(machine.cache)

        # EMPTY -> IN_FLIGHT -> CANCELLED_CONFIRMED -> READY
        machine.plan(list(range(300)), save=256, reuse=0)
        machine.confirm_cancelled(128)
        self.assertIs(machine.state, metal.PrefixCacheState.CANCELLED_CONFIRMED)
        with self.assertRaises(metal.StateTransitionError):
            machine.confirm_cancelled(128)
        with self.assertRaises(metal.StateTransitionError):
            machine.plan(list(range(300)), save=256, reuse=0)
        machine.commit(4096, ("m",), "abi")
        self.assertIs(machine.state, metal.PrefixCacheState.READY)
        self.assertEqual(machine.cache["checkpoint"], 128)

        # READY -> IN_FLIGHT -> CANCELLED_CONFIRMED -> EMPTY (invalidate)
        machine.plan(list(range(300)), save=256, reuse=128)
        machine.confirm_cancelled(128)
        machine.invalidate()
        self.assertIs(machine.state, metal.PrefixCacheState.EMPTY)
        self.assertIsNone(machine.cache)
        self.assertIsNone(machine.pending)

    def test_guest_run_state_machine_terminal_stickiness_and_validation(self):
        # Happy path: LAUNCHING -> RUNNING -> SAMPLING -> RUNNING -> COMPLETED
        run = metal.GuestRunMachine()
        self.assertIs(run.state, metal.GuestRunState.LAUNCHING)
        self.assertTrue(run.transition(metal.GuestRunState.RUNNING))
        self.assertTrue(run.transition(metal.GuestRunState.SAMPLING))
        self.assertTrue(run.transition(metal.GuestRunState.RUNNING))
        self.assertTrue(run.transition(metal.GuestRunState.COMPLETED))
        self.assertTrue(run.is_terminal)

        # Invalid non-terminal transitions raise StateTransitionError
        launching = metal.GuestRunMachine()
        with self.assertRaises(metal.StateTransitionError):
            launching.transition(metal.GuestRunState.COMPLETED)
        with self.assertRaises(metal.StateTransitionError):
            launching.transition(metal.GuestRunState.SAMPLING)

        # Terminal states are sticky and cannot be overwritten
        for terminal in (
            metal.GuestRunState.TIMED_OUT,
            metal.GuestRunState.CANCELLED,
            metal.GuestRunState.STOPPED_BY_CALLBACK,
            metal.GuestRunState.COMPLETED,
            metal.GuestRunState.FAILED,
        ):
            machine = metal.GuestRunMachine()
            if terminal in (metal.GuestRunState.COMPLETED, metal.GuestRunState.STOPPED_BY_CALLBACK):
                machine.transition(metal.GuestRunState.RUNNING)
            self.assertTrue(machine.transition(terminal))
            self.assertTrue(machine.is_terminal)
            for other in metal.GuestRunState:
                self.assertFalse(machine.transition(other))
                self.assertIs(machine.state, terminal)

        # STOPPED_BY_CALLBACK in generate() stays sticky even when wait() returns -15
        adapter = metal.MetalAdapter("unused", lambda op, payload: {})
        fake_process = mock.MagicMock()
        fake_process.pid = 99999
        fake_process.stdin = io.StringIO()
        fake_process.stdout = iter(["token 7\n", "token 8\n"])
        fake_process.poll.return_value = None
        fake_process.wait.return_value = -15
        with mock.patch.object(metal.subprocess, "Popen", return_value=fake_process), \
             mock.patch.object(metal.os, "killpg"), \
             contextlib.redirect_stdout(io.StringIO()):
            tokens = adapter.generate([1, 2], 2, on_token=lambda generated: len(generated) == 1)
        self.assertEqual(tokens, [7])

    def test_stream_state_machine_transitions(self):
        stream = metal.StreamStateMachine()
        self.assertIs(stream.state, metal.StreamState.IDLE)
        self.assertFalse(stream.started)

        stream.transition(metal.StreamState.TEXT_STREAMING)
        self.assertTrue(stream.started)
        stream.transition(metal.StreamState.TEXT_STREAMING)
        stream.transition(metal.StreamState.TOOL_EMITTED)
        stream.transition(metal.StreamState.TOOL_EMITTED)
        with self.assertRaises(metal.StateTransitionError):
            stream.transition(metal.StreamState.TEXT_STREAMING)
        stream.transition(metal.StreamState.FINISHED)

        for target in metal.StreamState:
            with self.assertRaises(metal.StateTransitionError):
                stream.transition(target)

        empty_stream = metal.StreamStateMachine()
        empty_stream.transition(metal.StreamState.FINISHED)
        self.assertTrue(empty_stream.started)

    @staticmethod
    @contextlib.contextmanager
    def _running_server(adapter):
        with metal.create_server(adapter, "127.0.0.1", 0) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            try:
                yield client
            finally:
                client.close()
                server.shutdown()
                worker.join()

    def test_content_part_arrays_across_all_roles_and_http_rejection(self):
        calls = []
        def tokenizer(op, payload):
            calls.append((op, payload))
            return {"prompt": "rendered"} if op == "apply-template" else {"tokens": [1, 2, 3]}

        adapter = metal.MetalAdapter("unused", tokenizer)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "Sys "}, {"type": "text", "text": "one."}]},
            {"role": "developer", "content": [{"type": "text", "text": "Dev "}, {"type": "text", "text": "two."}]},
            {"role": "user", "content": [{"type": "text", "text": "User "}, {"type": "text", "text": "three."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Asst "}, {"type": "text", "text": "four."}]},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Calling "}],
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "Tool "}, {"type": "text", "text": "five."}]},
        ]
        adapter.prompt_tokens(messages)
        prepared = calls[0][1]["messages"]
        self.assertEqual([m["role"] for m in prepared], ["system", "developer", "user", "assistant", "assistant", "tool"])
        self.assertEqual([m["content"] for m in prepared], ["Sys one.", "Dev two.", "User three.", "Asst four.", "Calling ", "Tool five."])

        real_prompt_adapter = FakeAdapter("OK")
        real_prompt_adapter.prompt_tokens = metal.MetalAdapter.prompt_tokens.__get__(real_prompt_adapter, FakeAdapter)
        with self._running_server(real_prompt_adapter) as client:
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}],
            }))
            res = client.getresponse()
            self.assertEqual(res.status, 400)
            self.assertEqual(json.loads(res.read())["error"]["type"], "invalid_request_error")

    def test_harmless_fields_on_chat_completions_alias_and_invalid_stream_options(self):
        with self._running_server(FakeAdapter("OK")) as client:
            client.request("POST", "/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "hi"}],
                "slot_id": 2,
                "metadata": {"request_id": "req-1"},
                "store": True,
                "reasoning_effort": "medium",
                "service_tier": "auto",
                "stream_options": {"include_usage": False},
            }))
            res = client.getresponse()
            self.assertEqual(res.status, 200)
            self.assertEqual(json.loads(res.read())["choices"][0]["message"]["content"], "OK")

            for bad_options in ({"unknown": True}, {"include_usage": "yes"}, "bad"):
                client.request("POST", "/v1/chat/completions", json.dumps({
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream_options": bad_options,
                }))
                err_res = client.getresponse()
                self.assertEqual(err_res.status, 400)
                self.assertEqual(json.loads(err_res.read())["error"]["type"], "invalid_request_error")

    def test_tool_choice_none_required_and_named_function_http_parity(self):
        tools = [
            {"type": "function", "function": {"name": "foo", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "bar", "parameters": {"type": "object"}}},
        ]

        class ToolParityAdapter(FakeAdapter):
            def __init__(self, output="", tool_calls=None):
                super().__init__(output)
                self.template_calls = []
                self.tool_calls = tool_calls or []

            def prompt_tokens(self, messages, response_format=None, tools=None, tool_choice=None, parallel_tool_calls=True):
                return metal.MetalAdapter.prompt_tokens(self, messages, response_format, tools, tool_choice, parallel_tool_calls)

            def tokenizer_request(self, op, payload):
                if op == "apply-template":
                    self.template_calls.append(payload)
                    return {"prompt": "rendered"}
                if op == "prompt-tokens":
                    return {"tokens": [1, 2, 3]}
                return super().tokenizer_request(op, payload)

        # tool_choice: "none" strips tools, ignores parsed tool_calls, and permits response_format.
        none_adapter = ToolParityAdapter(
            '{"ok":true}',
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "foo", "arguments": "{}"}}],
        )
        with self._running_server(none_adapter) as client:
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
                "tool_choice": "none",
                "response_format": {"type": "json_object"},
            }))
            res = client.getresponse()
            self.assertEqual(res.status, 200)
            payload = json.loads(res.read())
            self.assertEqual(payload["choices"][0]["finish_reason"], "stop")
            self.assertEqual(payload["choices"][0]["message"], {"role": "assistant", "content": '{"ok":true}'})
            self.assertEqual(none_adapter.template_calls[0]["tools"], [])
            self.assertEqual(none_adapter.template_calls[0]["tool_choice"], "none")

        # Named tool_choice filters tools to the selected function and sets required; unknown name -> 400.
        foo_call = [{"id": "c1", "type": "function", "function": {"name": "foo", "arguments": "{}"}}]
        named_adapter = ToolParityAdapter("", tool_calls=foo_call)
        with self._running_server(named_adapter) as client:
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "call foo"}],
                "tools": tools,
                "tool_choice": {"type": "function", "function": {"name": "foo"}},
            }))
            res = client.getresponse()
            self.assertEqual(res.status, 200)
            payload = json.loads(res.read())
            self.assertEqual(payload["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "foo")
            self.assertEqual([t["function"]["name"] for t in named_adapter.template_calls[0]["tools"]], ["foo"])
            self.assertEqual(named_adapter.template_calls[0]["tool_choice"], "required")

            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "call missing"}],
                "tools": tools,
                "tool_choice": {"type": "function", "function": {"name": "unknown_fn"}},
            }))
            bad_name = client.getresponse()
            self.assertEqual(bad_name.status, 400)
            self.assertEqual(json.loads(bad_name.read())["error"]["type"], "invalid_request_error")

            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "both"}],
                "tools": tools,
                "tool_choice": "required",
                "response_format": {"type": "json_object"},
            }))
            conflict = client.getresponse()
            self.assertEqual(conflict.status, 400)

        # tool_choice: "required" without tools -> 400; with tools but no emitted tool call -> 502.
        req_adapter = ToolParityAdapter("plain text without tool call", tool_calls=[])
        with self._running_server(req_adapter) as client:
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "need tool"}],
                "tool_choice": "required",
            }))
            self.assertEqual(client.getresponse().status, 400)

            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "need tool"}],
                "tools": tools,
                "tool_choice": "required",
            }))
            missed = client.getresponse()
            self.assertEqual(missed.status, 502)
            self.assertEqual(json.loads(missed.read())["error"]["type"], "invalid_model_output")

    def test_response_format_http_parity(self):
        # json_object accepts valid JSON object (including ```json fenced output).
        with self._running_server(FakeAdapter('```json\n{"status":"ok"}\n```')) as client:
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "json"}],
                "response_format": {"type": "json_object"},
            }))
            res = client.getresponse()
            self.assertEqual(res.status, 200)
            self.assertEqual(json.loads(res.read())["choices"][0]["message"]["content"], '{"status":"ok"}')

            # Unsupported response_format.type -> 400.
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "xml"}],
                "response_format": {"type": "xml"},
            }))
            bad_fmt = client.getresponse()
            self.assertEqual(bad_fmt.status, 400)
            self.assertEqual(json.loads(bad_fmt.read())["error"]["type"], "invalid_request_error")

        # json_object rejects non-object JSON and non-JSON with 502.
        for bad_output in ("[1,2,3]", "not json"):
            with self._running_server(FakeAdapter(bad_output)) as client:
                client.request("POST", "/v1/chat/completions", json.dumps({
                    "messages": [{"role": "user", "content": "json"}],
                    "response_format": {"type": "json_object"},
                }))
                res = client.getresponse()
                self.assertEqual(res.status, 502)
                self.assertEqual(json.loads(res.read())["error"]["type"], "invalid_model_output")

        # json_schema mismatch returns HTTP 502; unsupported schema returns 400.
        schema_adapter = FakeAdapter('{"verdict":"other"}')
        schema_adapter.prompt_tokens = metal.MetalAdapter.prompt_tokens.__get__(schema_adapter, FakeAdapter)
        schema_adapter.tokenizer = lambda op, payload: {"prompt": "rendered"} if op == "apply-template" else {"tokens": [1, 2, 3]}
        with self._running_server(schema_adapter) as client:
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "review"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"schema": {
                        "type": "object", "required": ["verdict"],
                        "properties": {"verdict": {"const": "ok"}}, "additionalProperties": False,
                    }},
                },
            }))
            mismatch = client.getresponse()
            self.assertEqual(mismatch.status, 502)
            self.assertEqual(json.loads(mismatch.read())["error"]["type"], "invalid_model_output")

            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "review"}],
                "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object", "patternProperties": {}}}},
            }))
            bad_schema = client.getresponse()
            self.assertEqual(bad_schema.status, 400)
            self.assertEqual(json.loads(bad_schema.read())["error"]["type"], "invalid_request_error")

    def test_token_limit_fields_and_context_length_exceeded_http(self):
        adapter = FakeAdapter("OK", prompt_size=100)
        adapter.context = 128
        with self._running_server(adapter) as client:
            # max_completion_tokens overrides max_tokens.
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 12,
                "max_completion_tokens": 5,
            }))
            res = client.getresponse()
            self.assertEqual(res.status, 200)
            self.assertEqual(adapter.requested_count, 5)

            # Invalid / non-positive token limits -> 400.
            for field in ("max_tokens", "max_completion_tokens"):
                for bad in (0, -3, True, "5"):
                    client.request("POST", "/v1/chat/completions", json.dumps({
                        "messages": [{"role": "user", "content": "hi"}],
                        field: bad,
                    }))
                    err = client.getresponse()
                    self.assertEqual(err.status, 400)
                    self.assertEqual(json.loads(err.read())["error"]["type"], "invalid_request_error")

            # Requested completion exceeding remaining context -> 400 context_length_exceeded.
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "hi"}],
                "max_completion_tokens": 40,
            }))
            over_rem = client.getresponse()
            self.assertEqual(over_rem.status, 400)
            self.assertEqual(json.loads(over_rem.read())["error"]["type"], "context_length_exceeded")

        # Prompt exceeding context -> 400 context_length_exceeded.
        over_prompt = FakeAdapter("OK", prompt_size=130)
        over_prompt.context = 128
        with self._running_server(over_prompt) as client:
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "long"}],
            }))
            res = client.getresponse()
            self.assertEqual(res.status, 400)
            self.assertEqual(json.loads(res.read())["error"]["type"], "context_length_exceeded")

    def test_streaming_sse_contract_and_finish_reasons(self):
        class UnstoppedAdapter(FakeAdapter):
            def generate(self, tokens, count, on_token=None, sampler=None, cancel_event=None,
                         reuse_checkpoint=0, save_checkpoint=0):
                generated = [7, 8]
                if on_token:
                    on_token(generated)
                return generated

        with self._running_server(FakeAdapter("Hello")) as client:
            # Default stream (include_usage omitted): no usage key or empty-choices usage frame.
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            }))
            res = client.getresponse()
            self.assertEqual(res.status, 200)
            self.assertEqual(res.getheader("Content-Type"), "text/event-stream")
            self.assertEqual(res.getheader("Cache-Control"), "no-cache")
            raw = res.read()
            self.assertTrue(raw.endswith(b"data: [DONE]\n\n"))
            frames = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: {")]
            self.assertTrue(all(frame["object"] == "chat.completion.chunk" for frame in frames))
            self.assertTrue(all("usage" not in frame for frame in frames))
            self.assertEqual(frames[0]["choices"], [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])
            self.assertEqual(frames[1]["choices"], [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}])
            self.assertEqual(frames[-1]["choices"], [{"index": 0, "delta": {}, "finish_reason": "stop"}])

            # With stream_options.include_usage=True: earlier frames have usage=None, final frame has choices=[] and usage.
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            }))
            inc_res = client.getresponse()
            inc_raw = inc_res.read()
            self.assertTrue(inc_raw.endswith(b"data: [DONE]\n\n"))
            inc_frames = [json.loads(line[6:]) for line in inc_raw.decode().splitlines() if line.startswith("data: {")]
            self.assertTrue(all(frame["usage"] is None for frame in inc_frames[:-1]))
            self.assertEqual(inc_frames[-2]["choices"], [{"index": 0, "delta": {}, "finish_reason": "stop"}])
            self.assertEqual(inc_frames[-1]["choices"], [])
            self.assertEqual(inc_frames[-1]["usage"], {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "prompt_tokens_details": {"cached_tokens": 0},
            })

        # Truncated output without stop token emits finish_reason="length".
        with self._running_server(UnstoppedAdapter("Partial")) as client:
            client.request("POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            }))
            raw = client.getresponse().read().decode()
            frames = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
            self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "length")

    def test_http_route_method_malformed_json_and_server_busy_parity(self):
        adapter = FakeAdapter("OK")
        adapter.lock_timeout = 0.02
        with self._running_server(adapter) as client:
            for path in ("/health", "/healthz"):
                client.request("GET", path)
                res = client.getresponse()
                self.assertEqual(res.status, 200)
                self.assertEqual(json.loads(res.read()), {"status": "ok"})

            for method, path, body in (
                ("GET", "/unknown", None),
                ("GET", "/v1/chat/completions", None),
                ("POST", "/v1/unknown", "{}"),
                ("POST", "/v1/models", "{}"),
            ):
                client.request(method, path, body)
                res = client.getresponse()
                self.assertEqual(res.status, 404)
                self.assertEqual(json.loads(res.read())["error"]["type"], "invalid_request_error")

            client.request("PUT", "/v1/chat/completions", "{}")
            put_res = client.getresponse()
            put_res.read()
            self.assertEqual(put_res.status, 501)

            for bad_body in ("", "{not-json", "[1,2]"):
                client.request("POST", "/v1/chat/completions", bad_body)
                res = client.getresponse()
                self.assertEqual(res.status, 400)
                self.assertEqual(json.loads(res.read())["error"]["type"], "invalid_request_error")

            client.request("POST", "/v1/chat/completions/input_tokens", json.dumps({"messages": [{"role": "user", "content": "hi"}]}))
            tok_res = client.getresponse()
            self.assertEqual(tok_res.status, 200)
            self.assertEqual(json.loads(tok_res.read()), {"input_tokens": 10})

            adapter.transaction_lock.acquire()
            try:
                for path in ("/v1/chat/completions", "/v1/chat/completions/input_tokens"):
                    client.request("POST", path, json.dumps({"messages": [{"role": "user", "content": "hi"}]}))
                    busy_res = client.getresponse()
                    self.assertEqual(busy_res.status, 503)
                    self.assertEqual(json.loads(busy_res.read())["error"]["type"], "server_busy")
            finally:
                adapter.transaction_lock.release()

    def test_persistent_prefix_cache_round_trip_save_and_reload(self):
        checkpoint = 288
        tokens = list(range(300))
        context = metal.DEFAULT_CONTEXT
        array_stride = context * 256 * 2
        global_cache_bytes = array_stride * 4 * 8 * 2
        slice_bytes = checkpoint * 256 * 2
        global_patterns = [
            bytes([0x10 + idx]) * slice_bytes
            for idx in range(64)
        ]
        local_pattern = (b"LOCAL-KV-FRAME--" * (metal.LOCAL_CHECKPOINT_BYTES // 16))

        with tempfile.NamedTemporaryFile(delete=False) as model_file:
            model_file.write(b"fake-gguf-model")
            model_path = model_file.name
        cache_dir = tempfile.mkdtemp(prefix="aiah-prefix-cache-test-")
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter1 = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=context,
                    model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                self.assertIs(adapter1.prefix_machine.state, metal.PrefixCacheState.EMPTY)
                storage_base = adapter1.checkpoint_marker_offset + metal.PAGE_BYTES
                for idx, pattern in enumerate(global_patterns):
                    metal._pwrite_all(adapter1.high_ram_fd, pattern, storage_base + idx * array_stride)
                    # Sentinel past 0..checkpoint-1 must not be included in prefix-cache.bin.
                    metal._pwrite_all(
                        adapter1.high_ram_fd,
                        b"\xff" * 64,
                        storage_base + idx * array_stride + slice_bytes,
                    )
                metal._pwrite_all(
                    adapter1.high_ram_fd,
                    local_pattern,
                    storage_base + global_cache_bytes,
                )

                reuse, save = adapter1._prefix_plan(tokens)
                self.assertEqual((reuse, save), (0, checkpoint))
                adapter1.prefix_machine.mark_started()
                adapter1.prefix_machine.mark_saved()
                adapter1._commit_prefix_cache()
            finally:
                adapter1.close()

            meta_path = pathlib.Path(cache_dir) / "prefix-cache.json"
            bin_path = pathlib.Path(cache_dir) / "prefix-cache.bin"
            self.assertTrue(meta_path.is_file())
            self.assertTrue(bin_path.is_file())
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(
                meta,
                {
                    "abi": metal.PREFIX_CACHE_ABI,
                    "context": context,
                    "model_size": os.stat(model_path).st_size,
                    "checkpoint": checkpoint,
                    "tokens": tokens[:checkpoint],
                    "last_tokens": tokens,
                },
            )
            self.assertEqual(bin_path.stat().st_size, 64 * slice_bytes + metal.LOCAL_CHECKPOINT_BYTES)

            with mock.patch.dict(os.environ, {"AIAH_METAL_PREFIX_CACHE_DIR": cache_dir}), \
                 mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter2 = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=context,
                    model=model_path,
                )
            try:
                self.assertIs(adapter2.prefix_machine.state, metal.PrefixCacheState.READY)
                self.assertEqual(adapter2.prefix_cache["checkpoint"], checkpoint)
                self.assertEqual(adapter2.prefix_cache["tokens"], tokens[:checkpoint])

                marker = os.pread(adapter2.high_ram_fd, 4, adapter2.checkpoint_marker_offset)
                self.assertEqual(marker, checkpoint.to_bytes(4, "little"))

                storage_base2 = adapter2.checkpoint_marker_offset + metal.PAGE_BYTES
                for idx, pattern in enumerate(global_patterns):
                    actual_global = metal._pread_exact(
                        adapter2.high_ram_fd,
                        slice_bytes,
                        storage_base2 + idx * array_stride,
                    )
                    self.assertEqual(actual_global, pattern)
                actual_local = metal._pread_exact(
                    adapter2.high_ram_fd,
                    metal.LOCAL_CHECKPOINT_BYTES,
                    storage_base2 + global_cache_bytes,
                )
                self.assertEqual(actual_local, local_pattern)

                reused_plan = adapter2._prefix_plan(tokens[:checkpoint] + [9001, 9002])
                self.assertEqual(reused_plan, (checkpoint, checkpoint))
                adapter2.invalidate_prefix_cache()
                # Re-attach loaded state isn't needed; verify divergent prefix resets reuse to 0.
                adapter2.prefix_machine.set_cache(meta | {"model": adapter2.prefix_model_identity})
                diverged_plan = adapter2._prefix_plan([9999] + tokens[1:checkpoint + 5])
                self.assertEqual(diverged_plan, (0, checkpoint))
            finally:
                adapter2.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(cache_dir, ignore_errors=True)

    def test_persistent_prefix_cache_rejects_mismatches_and_corrupt_files(self):
        checkpoint = 144
        tokens = list(range(160))
        context = metal.DEFAULT_CONTEXT
        slice_bytes = checkpoint * 1024 * 2

        with tempfile.NamedTemporaryFile(delete=False) as model_file:
            model_file.write(b"fake-gguf-model")
            model_path = model_file.name
        model_size = os.stat(model_path).st_size
        base_dir = tempfile.mkdtemp(prefix="aiah-prefix-cache-invalid-")
        try:
            valid_dir = pathlib.Path(base_dir) / "valid"
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                seed = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=context,
                    model=model_path,
                    prefix_cache_dir=valid_dir,
                )
            try:
                seed._prefix_plan(tokens)
                seed.prefix_machine.mark_started()
                seed.prefix_machine.mark_saved()
                seed._commit_prefix_cache()
            finally:
                seed.close()

            valid_meta = json.loads((valid_dir / "prefix-cache.json").read_text(encoding="utf-8"))
            valid_bin = (valid_dir / "prefix-cache.bin").read_bytes()
            self.assertEqual(len(valid_bin), 16 * slice_bytes + metal.LOCAL_CHECKPOINT_BYTES)

            scenarios = [
                ("wrong-abi", {**valid_meta, "abi": "wrong-abi"}, valid_bin),
                ("wrong-context", {**valid_meta, "context": context + 1024}, valid_bin),
                ("bool-context", {**valid_meta, "context": True}, valid_bin),
                ("wrong-model-size", {**valid_meta, "model_size": model_size + 1}, valid_bin),
                ("zero-checkpoint", {**valid_meta, "checkpoint": 0, "tokens": []}, valid_bin),
                ("unaligned-checkpoint", {**valid_meta, "checkpoint": 100, "tokens": tokens[:100]}, valid_bin),
                ("token-len-mismatch", {**valid_meta, "tokens": tokens[:64]}, valid_bin),
                ("bool-token", {**valid_meta, "tokens": [True] + tokens[1:checkpoint]}, valid_bin),
                ("truncated-bin", valid_meta, valid_bin[:-1]),
                ("oversized-bin", valid_meta, valid_bin + b"\x00"),
                ("missing-bin", valid_meta, None),
                ("corrupt-json", "{not-valid-json", valid_bin),
            ]

            for name, meta_value, bin_value in scenarios:
                with self.subTest(case=name):
                    case_dir = pathlib.Path(base_dir) / name
                    case_dir.mkdir()
                    if isinstance(meta_value, str):
                        (case_dir / "prefix-cache.json").write_text(meta_value, encoding="utf-8")
                    else:
                        (case_dir / "prefix-cache.json").write_text(json.dumps(meta_value), encoding="utf-8")
                    if bin_value is not None:
                        (case_dir / "prefix-cache.bin").write_bytes(bin_value)

                    with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                        adapter = metal.MetalAdapter(
                            "unused",
                            "unused-tokenizer",
                            context=context,
                            model=model_path,
                            prefix_cache_dir=case_dir,
                        )
                    try:
                        self.assertIs(adapter.prefix_machine.state, metal.PrefixCacheState.EMPTY)
                        self.assertIsNone(adapter.prefix_cache)
                        marker = os.pread(adapter.high_ram_fd, 4, adapter.checkpoint_marker_offset)
                        self.assertEqual(marker, b"\x00\x00\x00\x00")
                    finally:
                        adapter.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(base_dir, ignore_errors=True)

    def test_persistent_prefix_cache_bounds_and_io_error_guards(self):
        with tempfile.NamedTemporaryFile(delete=False) as model_file:
            model_file.write(b"fake-gguf-model")
            model_path = model_file.name
        cache_dir = tempfile.mkdtemp(prefix="aiah-prefix-cache-bounds-")
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=metal.DEFAULT_CONTEXT,
                    model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                # Shrink high_ram_bytes below cache span -> save must skip without writing or raising.
                original_high_ram_bytes = adapter.high_ram_bytes
                adapter.high_ram_bytes = adapter.checkpoint_marker_offset + metal.PAGE_BYTES + 1024
                adapter._prefix_plan(list(range(160)))
                adapter.prefix_machine.mark_started()
                adapter.prefix_machine.mark_saved()
                adapter._commit_prefix_cache()
                self.assertFalse((pathlib.Path(cache_dir) / "prefix-cache.json").exists())
                self.assertFalse((pathlib.Path(cache_dir) / "prefix-cache.bin").exists())

                # Restore high_ram_bytes, simulate os.replace failure -> save must not raise or leave temp files.
                adapter.high_ram_bytes = original_high_ram_bytes
                adapter._prefix_plan(list(range(160)))
                adapter.prefix_machine.mark_started()
                adapter.prefix_machine.mark_saved()
                with mock.patch.object(metal.os, "replace", side_effect=OSError("disk full")), \
                     contextlib.redirect_stderr(io.StringIO()):
                    adapter._commit_prefix_cache()
                self.assertEqual(list(pathlib.Path(cache_dir).iterdir()), [])
            finally:
                adapter.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(cache_dir, ignore_errors=True)

    def test_static_prefix_checkpoint_computes_aligned_lcp(self):
        # static_tokens has 300 common tokens + 3 trailing turn-end tokens; full_tokens has 500.
        static_prefix = list(range(300))
        static_tokens = static_prefix + [9001, 9002, 9003]
        full_tokens = static_prefix + list(range(5000, 5200))
        seen = []

        def tokenizer(op, payload):
            if op == "apply-template":
                msgs = payload["messages"]
                # Mirror Qwen3.5's Jinja template which requires at least one user turn.
                if not any(m.get("role") == "user" for m in msgs):
                    raise metal.AdapterError("No user query found in messages.", 502, "tokenizer_error")
                seen.append(msgs)
                return {"prompt": "rendered"}
            last = seen[-1]
            if last[-1]["role"] == "user" and last[-1]["content"] == "":
                return {"tokens": static_tokens}
            return {"tokens": full_tokens}

        adapter = metal.MetalAdapter("unused", tokenizer)
        messages = [
            {"role": "system", "content": "static system instructions"},
            {"role": "user", "content": "PR diff"},
        ]
        # 300 common tokens rounds down to 288 (18 * 16).
        self.assertEqual(adapter.static_prefix_checkpoint(messages, full_tokens=full_tokens), 288)
        self.assertEqual(
            seen[-1],
            [
                {"role": "system", "content": "static system instructions"},
                {"role": "user", "content": ""},
            ],
        )

        # Exact multiple of 16 across the entire prompt still leaves >= 1 suffix token.
        exact_multiple = list(range(256))
        self.assertEqual(
            adapter.static_prefix_checkpoint(
                [{"role": "system", "content": "only system"}],
                full_tokens=exact_multiple,
            ),
            240,
        )

        # User-only prompt without tools has no static prefix.
        self.assertEqual(
            adapter.static_prefix_checkpoint(
                [{"role": "user", "content": "hello"}],
                full_tokens=full_tokens,
            ),
            0,
        )

        # User-only prompt WITH tools probes with a synthetic empty user turn.
        tools = [{"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {}, "strict": False}}]
        seen.clear()
        self.assertEqual(
            adapter.static_prefix_checkpoint(
                [{"role": "user", "content": "hello"}],
                tools=tools,
                full_tokens=full_tokens,
            ),
            288,
        )
        self.assertEqual(seen[-1], [{"role": "user", "content": ""}])

    def test_persistent_prefix_cache_saves_static_checkpoint_and_preserves_disk_on_hit(self):
        static_checkpoint = 256
        run1_tokens = list(range(500))
        run2_tokens = list(range(static_checkpoint)) + list(range(7000, 7000 + (490 - static_checkpoint)))
        context = metal.DEFAULT_CONTEXT

        with tempfile.NamedTemporaryFile(delete=False) as model_file:
            model_file.write(b"fake-gguf-model")
            model_path = model_file.name
        cache_dir = tempfile.mkdtemp(prefix="aiah-prefix-static-cache-")
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter1 = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=context,
                    model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                reuse1, save1 = adapter1._prefix_plan(run1_tokens, static_checkpoint=static_checkpoint)
                self.assertEqual((reuse1, save1), (0, static_checkpoint))
                self.assertIsNone(adapter1.last_prefix_mismatch_at)
                adapter1.prefix_machine.mark_started()
                adapter1.prefix_machine.mark_saved()
                adapter1._commit_prefix_cache()
            finally:
                adapter1.close()

            meta_path = pathlib.Path(cache_dir) / "prefix-cache.json"
            bin_path = pathlib.Path(cache_dir) / "prefix-cache.bin"
            saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_meta["checkpoint"], static_checkpoint)
            self.assertEqual(saved_meta["tokens"], run1_tokens[:static_checkpoint])
            bin_mtime_before = bin_path.stat().st_mtime_ns

            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter2 = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=context,
                    model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                reuse2, save2 = adapter2._prefix_plan(run2_tokens, static_checkpoint=static_checkpoint)
                self.assertEqual((reuse2, save2), (static_checkpoint, 480))
                self.assertIsNone(adapter2.last_prefix_mismatch_at)
                adapter2.prefix_machine.mark_started()
                adapter2.prefix_machine.mark_saved()
                with mock.patch.object(adapter2, "_save_persistent_prefix_cache") as save_disk:
                    adapter2._commit_prefix_cache()
                save_disk.assert_not_called()
                self.assertEqual(adapter2.prefix_cache["checkpoint"], 480)
                self.assertEqual(adapter2.prefix_cache["tokens"], run2_tokens[:480])
                # Disk cache must still hold the 256-token reusable static prefix.
                disk_meta_after = json.loads(meta_path.read_text(encoding="utf-8"))
                self.assertEqual(disk_meta_after["checkpoint"], static_checkpoint)
                self.assertEqual(disk_meta_after["tokens"], run1_tokens[:static_checkpoint])
                self.assertEqual(bin_path.stat().st_mtime_ns, bin_mtime_before)
            finally:
                adapter2.close()

            # Also verify _completion threads static_checkpoint into _prefix_plan on cold miss.
            cache_dir2 = tempfile.mkdtemp(prefix="aiah-prefix-static-completion-")
            try:
                with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                    adapter3 = metal.MetalAdapter(
                        "unused",
                        "unused-tokenizer",
                        context=context,
                        model=model_path,
                        prefix_cache_dir=cache_dir2,
                    )
                try:
                    adapter3.prompt_tokens = lambda msgs, *a, **kw: (
                        list(range(300)) + [9999]
                        if msgs and msgs[-1].get("role") == "user" and msgs[-1].get("content") == ""
                        else run1_tokens
                    )
                    plans = []

                    def fake_generate(tokens, count, on_token=None, sampler=None, cancel_event=None,
                                      reuse_checkpoint=0, save_checkpoint=0):
                        plans.append((reuse_checkpoint, save_checkpoint))
                        return [7, 1]

                    adapter3.generate = fake_generate
                    adapter3.decode = lambda tokens: "ok"
                    adapter3.completion({
                        "messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "diff 1"},
                        ],
                        "max_tokens": 4,
                    })
                    self.assertEqual(plans, [(0, 288)])
                    meta2 = json.loads((pathlib.Path(cache_dir2) / "prefix-cache.json").read_text(encoding="utf-8"))
                    self.assertEqual(meta2["checkpoint"], 288)
                finally:
                    adapter3.close()
            finally:
                shutil.rmtree(cache_dir2, ignore_errors=True)
        finally:
            os.unlink(model_path)
            shutil.rmtree(cache_dir, ignore_errors=True)

    def test_prefix_mismatch_at_reports_exact_index_and_logs_telemetry(self):
        with tempfile.NamedTemporaryFile(delete=False) as model_file:
            model_file.write(b"fake-gguf-model")
            model_path = model_file.name
        cache_dir = tempfile.mkdtemp(prefix="aiah-prefix-mismatch-")
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                seed = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=metal.DEFAULT_CONTEXT,
                    model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                seed._prefix_plan(list(range(300)))
                seed.prefix_machine.mark_started()
                seed.prefix_machine.mark_saved()
                seed._commit_prefix_cache()
            finally:
                seed.close()

            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=metal.DEFAULT_CONTEXT,
                    model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                # Cached checkpoint is 288 tokens [0..287]; diverge at index 173 -> 160 (10 * 16).
                diverged = list(range(173)) + [8888] + list(range(174, 400))
                reuse, save = adapter._prefix_plan(diverged, static_checkpoint=128)
                self.assertEqual((reuse, save), (0, 160))
                self.assertEqual(adapter.last_prefix_mismatch_at, 173)

                fake_process = mock.MagicMock()
                fake_process.pid = 99999
                fake_process.stdin = io.StringIO()
                fake_process.stdout = iter(["cache saved: 160\n", "token 7\n"])
                fake_process.poll.return_value = 0
                fake_process.wait.return_value = 0
                captured = io.StringIO()
                with mock.patch.object(metal.subprocess, "Popen", return_value=fake_process), \
                     contextlib.redirect_stdout(captured):
                    adapter.generate(diverged, 1, reuse_checkpoint=reuse, save_checkpoint=save)
                telemetry_lines = [
                    line for line in captured.getvalue().splitlines()
                    if line.startswith("metal-generation ")
                ]
                self.assertEqual(len(telemetry_lines), 1)
                payload = json.loads(telemetry_lines[0].removeprefix("metal-generation "))
                self.assertEqual(payload["prefix_mismatch_at"], 173)

                # Shorter matching prompt misses due to len(tokens) <= checkpoint -> mismatch_at == len(tokens).
                adapter.prefix_machine.set_cache({
                    "abi": metal.PREFIX_CACHE_ABI,
                    "context": metal.DEFAULT_CONTEXT,
                    "model": adapter.prefix_model_identity,
                    "checkpoint": 256,
                    "tokens": list(range(256)),
                })
                adapter._prefix_plan(list(range(200)))
                self.assertEqual(adapter.last_prefix_mismatch_at, 200)

                # Matching prefix clears last_prefix_mismatch_at and omits prefix_mismatch_at from telemetry.
                adapter.prefix_machine.set_cache({
                    "abi": metal.PREFIX_CACHE_ABI,
                    "context": metal.DEFAULT_CONTEXT,
                    "model": adapter.prefix_model_identity,
                    "checkpoint": 256,
                    "tokens": list(range(256)),
                })
                reuse_hit, save_hit = adapter._prefix_plan(list(range(300)))
                self.assertEqual(reuse_hit, 256)
                self.assertIsNone(adapter.last_prefix_mismatch_at)

                fake_process2 = mock.MagicMock()
                fake_process2.pid = 99999
                fake_process2.stdin = io.StringIO()
                fake_process2.stdout = iter(["cache restored: 256\n", "cache saved: 288\n", "token 7\n"])
                fake_process2.poll.return_value = 0
                fake_process2.wait.return_value = 0
                captured2 = io.StringIO()
                with mock.patch.object(metal.subprocess, "Popen", return_value=fake_process2), \
                     contextlib.redirect_stdout(captured2):
                    adapter.generate(list(range(300)), 1, reuse_checkpoint=reuse_hit, save_checkpoint=save_hit)
                payload2 = json.loads([
                    line for line in captured2.getvalue().splitlines()
                    if line.startswith("metal-generation ")
                ][0].removeprefix("metal-generation "))
                self.assertNotIn("prefix_mismatch_at", payload2)
            finally:
                adapter.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(cache_dir, ignore_errors=True)

    def test_adaptive_empirical_lcp_promotes_persistent_checkpoint_across_runs(self):
        static_checkpoint = 128
        shared_prefix = list(range(520))
        run1_tokens = shared_prefix + list(range(1000, 1080))  # 600 tokens
        run2_tokens = shared_prefix + list(range(2000, 2075))  # 595 tokens (LCP = 520 -> 512)
        run3_tokens = shared_prefix + list(range(3000, 3070))  # 590 tokens (LCP = 520 -> 512)
        context = metal.DEFAULT_CONTEXT

        with tempfile.NamedTemporaryFile(delete=False) as model_file:
            model_file.write(b"fake-gguf-model")
            model_path = model_file.name
        cache_dir = tempfile.mkdtemp(prefix="aiah-prefix-adaptive-lcp-")
        try:
            # Run 1 (cold): saves static_checkpoint=128 + full last_tokens (600) to disk.
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter1 = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=context,
                    model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                reuse1, save1 = adapter1._prefix_plan(run1_tokens, static_checkpoint=static_checkpoint)
                self.assertEqual((reuse1, save1), (0, 128))
                adapter1.prefix_machine.mark_started()
                adapter1.prefix_machine.mark_saved()
                adapter1._commit_prefix_cache()

                # Turn 2 in Run 1 must NOT promote Run 1's own session suffix to disk.
                turn2_run1 = run1_tokens + list(range(5000, 5200))
                reuse1_t2, save1_t2 = adapter1._prefix_plan(turn2_run1, static_checkpoint=static_checkpoint)
                self.assertEqual((reuse1_t2, save1_t2), (128, 784))
                adapter1.prefix_machine.mark_started()
                adapter1.prefix_machine.mark_saved()
                with mock.patch.object(adapter1, "_save_persistent_prefix_cache") as save_disk_r1_t2:
                    adapter1._commit_prefix_cache()
                save_disk_r1_t2.assert_not_called()
            finally:
                adapter1.close()

            meta_path = pathlib.Path(cache_dir) / "prefix-cache.json"
            bin_path = pathlib.Path(cache_dir) / "prefix-cache.bin"
            meta1 = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta1["checkpoint"], 128)
            self.assertEqual(meta1["tokens"], run1_tokens[:128])
            self.assertEqual(meta1["last_tokens"], run1_tokens)

            # Run 2 (fresh adapter): hits 128, empirically discovers LCP=520 -> emp_cp=512, promotes disk!
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter2 = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=context,
                    model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                self.assertEqual(adapter2.persistent_checkpoint, 128)
                self.assertEqual(adapter2.persistent_last_tokens, run1_tokens)
                reuse2, save2 = adapter2._prefix_plan(run2_tokens, static_checkpoint=static_checkpoint)
                self.assertEqual((reuse2, save2), (128, 512))
                adapter2.prefix_machine.mark_started()
                adapter2.prefix_machine.mark_saved()
                adapter2._commit_prefix_cache()

                # Turn 2+ in Run 2 must NOT overwrite disk cache with multi-turn suffixes.
                turn2_run2 = run2_tokens + list(range(6000, 6200))
                reuse2_t2, save2_t2 = adapter2._prefix_plan(turn2_run2, static_checkpoint=static_checkpoint)
                self.assertEqual((reuse2_t2, save2_t2), (512, 784))
                adapter2.prefix_machine.mark_started()
                adapter2.prefix_machine.mark_saved()
                with mock.patch.object(adapter2, "_save_persistent_prefix_cache") as save_disk_r2_t2:
                    adapter2._commit_prefix_cache()
                save_disk_r2_t2.assert_not_called()
            finally:
                adapter2.close()

            meta2 = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta2["checkpoint"], 512)
            self.assertEqual(meta2["tokens"], run2_tokens[:512])
            self.assertEqual(meta2["last_tokens"], run2_tokens)
            bin_mtime_after_run2 = bin_path.stat().st_mtime_ns

            # Run 3 (fresh adapter): hits reuse == 512 and does NOT overwrite disk cache!
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter3 = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=context,
                    model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                self.assertEqual(adapter3.persistent_checkpoint, 512)
                self.assertEqual(adapter3.persistent_last_tokens, run2_tokens)
                reuse3, save3 = adapter3._prefix_plan(run3_tokens, static_checkpoint=static_checkpoint)
                self.assertEqual((reuse3, save3), (512, 576))
                adapter3.prefix_machine.mark_started()
                adapter3.prefix_machine.mark_saved()
                with mock.patch.object(adapter3, "_save_persistent_prefix_cache") as save_disk_r3:
                    adapter3._commit_prefix_cache()
                save_disk_r3.assert_not_called()
                self.assertEqual(bin_path.stat().st_mtime_ns, bin_mtime_after_run2)
                self.assertEqual(json.loads(meta_path.read_text(encoding="utf-8"))["checkpoint"], 512)
            finally:
                adapter3.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(cache_dir, ignore_errors=True)

    def test_persistent_warm_guest_reuses_vm_and_handles_early_stop(self):
        guest_dir = tempfile.mkdtemp(prefix="aiah-warm-guest-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-warm-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path
                )
            try:
                fake_stdout_lines = io.StringIO(
                    "SMP workers ready: 4\n"
                    "ISA: avx512-vnni\n"
                    "guest-ready\n"
                    "token 11\n"
                    "token 22\n"
                    "request-done\n"
                    "token 33\n"
                    "token 44\n"
                    "request-done\n"
                )
                writes = []

                class FakeStdin:
                    def write(self, data):
                        writes.append(data)
                        return len(data)
                    def flush(self):
                        pass
                    def close(self):
                        pass

                fake_proc = mock.MagicMock()
                fake_proc.pid = 77777
                fake_proc.poll.return_value = None
                fake_proc.wait.return_value = 0
                fake_proc.stdin = FakeStdin()
                fake_proc.stdout = fake_stdout_lines

                with mock.patch.object(adapter, "_can_use_warm_guest", return_value=True), \
                     mock.patch.dict(os.environ, {"AIAH_METAL_KVM_BIN": "/bin/true"}), \
                     mock.patch.object(metal.subprocess, "Popen", return_value=fake_proc) as popen_mock:
                    out1 = adapter.generate([1, 2, 3], 2)
                    self.assertEqual(out1, [11, 22])
                    # Verify tokens & PersistentRequest were written into warm_sampler_fd
                    raw_toks = metal._pread_exact(adapter._warm_sampler_fd, 6, metal.TOKEN_BASE_BYTES)
                    self.assertEqual(raw_toks, b"1,2,3\x00")
                    req1 = metal.struct.unpack(
                        "<6I",
                        metal._pread_exact(adapter._warm_sampler_fd, 24, metal.PERSISTENT_REQ_BYTES),
                    )
                    self.assertEqual(req1, (2, 0, 0, 0, 0, 0))

                    # Second request triggers early stop after token 33 and keeps the warm VM alive!
                    out2 = adapter.generate([4, 5], 5, on_token=lambda toks: len(toks) >= 1)
                    self.assertEqual(out2, [33])
                    self.assertEqual(popen_mock.call_count, 1)
                    self.assertEqual(writes, ["go\n", "go\n"])
                    stop_flag = metal.struct.unpack(
                        "<I",
                        metal._pread_exact(adapter._warm_sampler_fd, 4, metal.PERSISTENT_REQ_BYTES + 20),
                    )[0]
                    self.assertEqual(stop_flag, 1)
                    self.assertIs(adapter._warm_proc, fake_proc)
            finally:
                adapter.close()
            self.assertIn("quit\n", writes)
            self.assertIsNone(adapter._warm_proc)
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)

    def test_sample_spec_batch_accept_and_mid_batch_early_stop(self):
        guest_dir = tempfile.mkdtemp(prefix="aiah-spec-guest-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-spec-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        try:
            tok_calls = []

            class FakeTokenizer:
                def __call__(self, op, payload):
                    tok_calls.append(op)
                    if op == "init-sampler":
                        return {"ready": True}
                    if op == "sample":
                        return {"token": 10}
                    if op == "sample-spec":
                        return {"tokens": [20, 30, 40]}
                    raise AssertionError(f"unexpected op {op}")

                def close(self):
                    pass

            with mock.patch.object(metal, "TokenizerProcess", return_value=FakeTokenizer()):
                adapter = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path
                )
            try:
                fake_stdout = io.StringIO(
                    "SMP workers ready: 4\n"
                    "ISA: avx512-vnni\n"
                    "guest-ready\n"
                    "sample\n"
                    "token 10\n"
                    "sample-spec\n"
                    "token 20\n"
                    "token 30\n"
                    "token 40\n"
                    "request-done\n"
                    "sample-spec\n"
                    "token 20\n"
                    "token 30\n"
                    "sample-spec\n"
                    "request-done\n"
                )
                fake_proc = mock.MagicMock()
                fake_proc.pid = 88888
                fake_proc.poll.return_value = None
                fake_proc.wait.return_value = 0
                fake_proc.stdin = mock.MagicMock()
                fake_proc.stdout = fake_stdout

                sampler = {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "seed": 0, "prompt_tokens": [1, 2]}
                with mock.patch.object(adapter, "_can_use_warm_guest", return_value=True), \
                     mock.patch.dict(os.environ, {"AIAH_METAL_KVM_BIN": "/bin/true"}), \
                     mock.patch.object(metal.subprocess, "Popen", return_value=fake_proc):
                    out1 = adapter.generate([1, 2, 3], 4, sampler=sampler)
                    self.assertEqual(out1, [10, 20, 30, 40])
                    # Second request stops mid-spec-batch after token 20 and drains a follow-up sample-spec cleanly.
                    out2 = adapter.generate([1, 2, 3], 4, sampler=sampler, on_token=lambda toks: len(toks) >= 1)
                    self.assertEqual(out2, [20])
                    sync_val = metal.struct.unpack(
                        "<I",
                        metal._pread_exact(adapter._warm_sampler_fd, 4, metal.SAMPLER_SYNC_BYTES),
                    )[0]
                    self.assertEqual(sync_val, 1)
            finally:
                adapter.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)

    def test_multi_slot_ram_prefix_cache_lru_hits_across_alternating_templates(self):
        with tempfile.NamedTemporaryFile(delete=False) as model_file:
            model_file.write(b"fake-gguf-model")
            model_path = model_file.name
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=metal.DEFAULT_CONTEXT,
                    model=model_path,
                )
            try:
                templates = [[(idx + 1) * 1000 + i for i in range(300)] for idx in range(9)]
                with mock.patch.object(adapter, "_can_use_warm_guest", return_value=True):
                    # Fill RAM slots 1..8 with 8 distinct templates.
                    for idx in range(8):
                        self.assertEqual(adapter._prefix_plan(templates[idx]), (0, 288))
                        self.assertEqual(
                            (adapter._pending_reuse_slot, adapter._pending_save_ram_slot),
                            (0, idx + 1),
                        )
                        adapter.prefix_machine.mark_started()
                        adapter.prefix_machine.mark_saved()
                        adapter._commit_prefix_cache()

                    # Touch template 0 again -> slot 0 holds template 7, RAM slot 1 hits template 0 at 288!
                    self.assertEqual(adapter._prefix_plan(templates[0][:288] + [999, 998]), (288, 288))
                    self.assertEqual((adapter._pending_reuse_slot, adapter._pending_save_ram_slot), (1, 0))
                    self.assertTrue(adapter._pending_skip_slot0_save)
                    adapter.prefix_machine.mark_started()
                    adapter.prefix_machine.mark_saved()
                    adapter._commit_prefix_cache()

                    # Template 8 -> evicts LRU RAM slot 2 (template 1 was oldest; slot 1 was touched more recently!).
                    self.assertEqual(adapter._prefix_plan(templates[8]), (0, 288))
                    self.assertEqual((adapter._pending_reuse_slot, adapter._pending_save_ram_slot), (0, 2))
                    adapter.prefix_machine.mark_started()
                    adapter.prefix_machine.mark_saved()
                    adapter._commit_prefix_cache()

                    # Template 0 (slot 1) and Template 7 (slot 8) still hit!
                    self.assertEqual(adapter._prefix_plan(templates[0][:288] + [777]), (288, 288))
                    self.assertEqual(adapter._pending_reuse_slot, 1)
                    adapter.prefix_machine.mark_started()
                    adapter.prefix_machine.mark_saved()
                    adapter._commit_prefix_cache()
                    self.assertEqual(adapter._prefix_plan(templates[7][:288] + [776]), (288, 288))
                    self.assertEqual(adapter._pending_reuse_slot, 8)
            finally:
                adapter.close()
        finally:
            os.unlink(model_path)

    def test_schema_and_tool_draft_hints_seed_warm_guest_buffer(self):
        fmt = {
            "type": "json_schema",
            "json_schema": {
                "name": "review",
                "schema": {
                    "oneOf": [
                        {"type": "object", "properties": {"verdict": {"const": "no finding"}}},
                        {"type": "object", "properties": {"verdict": {"const": "finding"}, "line": {"type": "integer"}}},
                    ]
                },
            },
        }
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup_receipt",
                    "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
                },
            }
        ]
        frags = metal.MetalAdapter._build_draft_hint_fragments(fmt, tools, "required")
        self.assertTrue(any('"no finding"' in f for f in frags))
        self.assertTrue(any("<function=lookup_receipt>" in f and "<parameter=id>" in f for f in frags))

        enum_fmt = {
            "type": "json_schema",
            "json_schema": {
                "name": "focused_review",
                "schema": {
                    "type": "object",
                    "properties": {
                        "verdict": {"type": "string", "enum": ["no finding", "unknown", "finding"]},
                        "findings": {"type": "array", "items": {"type": "string"}},
                    },
                },
            },
        }
        enum_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                    },
                },
            }
        ]
        enum_frags = metal.MetalAdapter._build_draft_hint_fragments(enum_fmt, enum_tools, "auto")
        self.assertTrue(any('"no finding"' in f for f in enum_frags))
        self.assertTrue(any('"unknown"' in f for f in enum_frags))
        self.assertTrue(any('"finding"' in f for f in enum_frags))
        self.assertTrue(any('"findings":[]' in f for f in enum_frags))
        self.assertTrue(any("<parameter=unit>\ncelsius\n</parameter>" in f for f in enum_frags))

        init_payloads = []

        def fake_tokenizer(op, payload):
            if op == "tokenize":
                return {"tokens": [10, 20, 30, 40]}
            if op == "init-sampler":
                init_payloads.append(payload)
                return {"ready": True}
            if op == "sample":
                return {"token": 248046}
            raise AssertionError(f"unexpected op {op}")

        with tempfile.NamedTemporaryFile(delete=False) as tf:
            sampler_path = tf.name
            tf.truncate(metal.SAMPLER_BYTES)
        try:
            adapter = metal.MetalAdapter("/tmp/guest", fake_tokenizer)
            adapter._can_use_warm_guest = lambda: True

            class FakeWarmProc:
                def __init__(self):
                    self.stdin = io.StringIO()
                    self.stdout = io.StringIO("sample\ntoken 248046\nrequest-done\n")
                    self.pid = 99999

                def poll(self):
                    return None

                def wait(self, timeout=None):
                    return 0

            def fake_ensure_warm():
                # Simulate cold warm-guest startup calling _close_warm_guest() before launching.
                adapter._close_warm_guest()
                adapter._warm_sampler_path = sampler_path
                adapter._warm_sampler_fd = os.open(sampler_path, os.O_RDWR)
                adapter._warm_vcpus = 4
                adapter._warm_isa = "avx512-vnni"
                adapter._warm_proc = FakeWarmProc()
                return adapter._warm_proc

            adapter._ensure_warm_guest = fake_ensure_warm
            adapter._prepare_draft_hints(fmt, tools, "required")
            out = adapter.generate(
                [1, 2, 3],
                4,
                sampler={"temperature": 0, "top_p": 1, "top_k": 1, "presence_penalty": 0, "frequency_penalty": 0},
            )
            self.assertEqual(out, [248046])
            self.assertEqual(len(init_payloads), 1)
            self.assertIn("draft_hints", init_payloads[0])
            self.assertGreater(len(init_payloads[0]["draft_hints"]), 0)
            with open(sampler_path, "rb") as sf:
                sf.seek(metal.SAMPLER_HINT_COUNT_BYTES)
                hint_count = metal.struct.unpack("<I", sf.read(4))[0]
            self.assertGreater(hint_count, 0)
            if adapter._warm_sampler_fd is not None:
                os.close(adapter._warm_sampler_fd)
                adapter._warm_sampler_fd = None
        finally:
            if os.path.exists(sampler_path):
                os.unlink(sampler_path)


    def test_dual_save_static_and_full_prefix_in_warm_ram_slots(self):
        with tempfile.NamedTemporaryFile(delete=False) as model_file:
            model_file.write(b"fake-gguf-model")
            model_path = model_file.name
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=metal.DEFAULT_CONTEXT,
                    model=model_path,
                )
            try:
                static_prefix = [100 + i for i in range(192)]
                req1 = static_prefix + [5000 + i for i in range(160)]
                req2_same_static = static_prefix + [9000 + i for i in range(120)]
                req3_same_full = req1[:336] + [7777, 7778]
                with mock.patch.object(adapter, "_can_use_warm_guest", return_value=True):
                    # Cold request saves BOTH full (336 -> slot 1) AND static (192 -> slot 2).
                    self.assertEqual(adapter._prefix_plan(req1, static_checkpoint=192), (0, 336))
                    self.assertEqual(adapter._pending_save_ram_slot, 1)
                    self.assertEqual(adapter._pending_save_checkpoint_2, 192)
                    self.assertEqual(adapter._pending_save_ram_slot_2, 2)
                    adapter.prefix_machine.mark_started()
                    adapter.prefix_machine.mark_saved()
                    adapter._commit_prefix_cache()

                    # New request sharing only the static prefix gets an instant warm RAM hit at 192!
                    self.assertEqual(adapter._prefix_plan(req2_same_static, static_checkpoint=192), (192, 304))
                    self.assertEqual(adapter._pending_reuse_slot, 2)
                    self.assertEqual(adapter._pending_save_checkpoint_2, 0)
                    adapter.prefix_machine.mark_started()
                    adapter.prefix_machine.mark_saved()
                    adapter._commit_prefix_cache()

                    # Follow-up on req1 still hits the full 336 checkpoint in RAM slot 1!
                    self.assertEqual(adapter._prefix_plan(req3_same_full, static_checkpoint=192), (336, 336))
                    self.assertEqual(adapter._pending_reuse_slot, 1)
            finally:
                adapter.close()
        finally:
            os.unlink(model_path)


    def test_tokenizer_fast_path_sample_and_incremental_stream_decode(self):
        proc = object.__new__(metal.TokenizerProcess)
        proc.lock = metal.threading.Lock()

        class FakeChild:
            def __init__(self, out_text):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO(out_text)

            def poll(self):
                return None

        proc.child = FakeChild("42\n10,20,30\n")
        self.assertEqual(proc.sample_fast(), 42)
        self.assertEqual(proc.sample_spec_fast(), [10, 20, 30])
        self.assertEqual(proc.child.stdin.getvalue(), "S\nP\n")

        # Verify incremental streaming detokenize produces exact full-decode text
        # without O(N^2) full-prefix detokenize calls.
        vocab_map = {i: f"w{i} " for i in range(1, 30)}
        decode_lens = []

        def fake_tokenizer(op, payload):
            if op == "apply-template":
                return {"prompt": "user"}
            if op == "prompt-tokens":
                return {"tokens": [1, 2, 3]}
            if op == "detokenize":
                toks = payload["tokens"]
                decode_lens.append(len(toks))
                return {"content": "".join(vocab_map[t] for t in toks)}
            raise AssertionError(f"unexpected op {op}")

        adapter = metal.MetalAdapter("/tmp/guest", fake_tokenizer)
        out_toks = list(range(10, 26))
        adapter.generate = lambda tokens, count, on_token=None, **kw: [
            on_token(out_toks[: i + 1]) for i in range(len(out_toks))
        ] and out_toks
        chunks = []
        res = adapter._completion(
            {"messages": [{"role": "user", "content": "hi"}], "stream": True},
            on_text=chunks.append,
        )
        expected = "".join(vocab_map[t] for t in out_toks)
        self.assertEqual("".join(chunks), expected)
        self.assertEqual(res[0], expected)
        self.assertTrue(any(l <= 5 for l in decode_lens))

    def test_ram_slot_hit_skips_slot0_checkpoint_and_parses_spec_stats(self):
        guest_dir = tempfile.mkdtemp(prefix="aiah-skip-slot0-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-skip-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path
                )
            try:
                toks_a = [100 + i for i in range(300)]
                toks_b = [2000 + i for i in range(300)]
                fake_stdout = io.StringIO(
                    "SMP workers ready: 4\n"
                    "ISA: avx512-vnni\n"
                    "guest-ready\n"
                    "cache restored: 288\n"
                    "spec-stats 4 9\n"
                    "token 11\n"
                    "token 22\n"
                    "request-done\n"
                )
                fake_proc = mock.MagicMock()
                fake_proc.pid = 77779
                fake_proc.poll.return_value = None
                fake_proc.wait.return_value = 0
                fake_proc.stdin = io.StringIO()
                fake_proc.stdout = fake_stdout

                with mock.patch.object(adapter, "_can_use_warm_guest", return_value=True), \
                     mock.patch.dict(os.environ, {"AIAH_METAL_KVM_BIN": "/bin/true"}), \
                     mock.patch.object(metal.subprocess, "Popen", return_value=fake_proc):
                    # Populate RAM slot 1 with A, and slot 0 + RAM slot 2 with B.
                    adapter._prefix_plan(toks_a)
                    adapter.prefix_machine.mark_started()
                    adapter.prefix_machine.mark_saved()
                    adapter._commit_prefix_cache()
                    adapter._prefix_plan(toks_b)
                    adapter.prefix_machine.mark_started()
                    adapter.prefix_machine.mark_saved()
                    adapter._commit_prefix_cache()

                    # Hit RAM slot 1 with exact aligned length (288) -> must pass save_checkpoint=0 to guest!
                    reuse, save = adapter._prefix_plan(toks_a[:288] + [999, 998])
                    self.assertEqual((reuse, save), (288, 288))
                    self.assertEqual(adapter._pending_reuse_slot, 1)
                    self.assertTrue(adapter._pending_skip_slot0_save)
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        out = adapter.generate(
                            toks_a[:288] + [999, 998],
                            2,
                            reuse_checkpoint=reuse,
                            save_checkpoint=save,
                        )
                    self.assertEqual(out, [11, 22])
                    req = metal.struct.unpack(
                        "<13I",
                        metal._pread_exact(adapter._warm_sampler_fd, 52, metal.PERSISTENT_REQ_BYTES),
                    )
                    # Field 3 is reuse_checkpoint (288), field 4 is guest_save_checkpoint (0!), field 6 is reuse_slot (1).
                    self.assertEqual(req[3], 288)
                    self.assertEqual(req[4], 0)
                    self.assertEqual(req[6], 1)
                    telemetry = json.loads(
                        [l for l in buf.getvalue().splitlines() if l.startswith("metal-generation ")][0]
                        .removeprefix("metal-generation ")
                    )
                    self.assertEqual(telemetry["saved_prefix_tokens"], 288)
                    self.assertEqual(telemetry["spec_events"], 4)
                    self.assertEqual(telemetry["spec_accepted_drafts"], 9)
                    adapter.prefix_machine.mark_started()
                    adapter.prefix_machine.mark_saved()
                    adapter._commit_prefix_cache()
                    # Slot 0 still holds B because guest skipped model_checkpoint(0).
                    self.assertEqual(adapter.prefix_cache["tokens"], toks_b[:288])
            finally:
                adapter.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)

    def test_unconstrained_draft_hints_extract_tool_protocol_and_receipts(self):
        frags_protocol = metal.MetalAdapter._build_draft_hint_fragments(
            None,
            [],
            "none",
            messages=[
                {"role": "system", "content": "# Tool protocol\n- lookup_receipt: Get receipt.\n"},
                {"role": "user", "content": "Look up receipt"},
            ],
        )
        self.assertTrue(any("lookup_receipt" in f for f in frags_protocol))

        frags_tool = metal.MetalAdapter._build_draft_hint_fragments(
            None,
            [],
            "none",
            messages=[
                {"role": "user", "content": "Return only the receipt number."},
                {"role": "tool", "tool_call_id": "c1", "content": '{"receipt":"ab12cd34"}'},
            ],
        )
        self.assertTrue(any("ab12cd34" in f for f in frags_tool))

        frags_word = metal.MetalAdapter._build_draft_hint_fragments(
            None,
            [],
            "none",
            messages=[{"role": "user", "content": "Reply with only the word OK."}],
        )
        self.assertTrue(any("OK" in f for f in frags_word))

    def test_batched_sync_file_in_sync_out_batch_async_persist_and_preboot(self):
        guest_dir = tempfile.mkdtemp(prefix="aiah-batch-guest-")
        cache_dir = tempfile.mkdtemp(prefix="aiah-batch-cache-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-batch-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        try:
            # First adapter saves a persistent cache via sync-out-batch + async persist thread.
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter1 = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                adapter1._async_persist = True
                writes_out = []

                class FakeStdinOut:
                    def write(self, data):
                        writes_out.append(data)
                        return len(data)
                    def flush(self):
                        pass
                    def close(self):
                        pass

                fake_proc_out = mock.MagicMock()
                fake_proc_out.pid = 77781
                fake_proc_out.poll.return_value = None
                fake_proc_out.wait.return_value = 0
                fake_proc_out.stdin = FakeStdinOut()
                fake_proc_out.stdout = io.StringIO("synced\n")
                adapter1._warm_proc = fake_proc_out

                tokens = [100 + i for i in range(160)]
                adapter1._prefix_plan(tokens)
                adapter1.prefix_machine.mark_started()
                adapter1.prefix_machine.mark_saved()
                adapter1._commit_prefix_cache()
                # Single batched sync-out-batch command instead of 66 round-trips!
                self.assertEqual(len(writes_out), 1)
                self.assertTrue(writes_out[0].startswith("sync-out-batch\n"))
                self.assertTrue(writes_out[0].endswith("\nend\n"))
            finally:
                # close() must join the background flush thread before returning.
                adapter1.close()

            meta_path = pathlib.Path(cache_dir) / "prefix-cache.json"
            bin_path = pathlib.Path(cache_dir) / "prefix-cache.bin"
            self.assertTrue(meta_path.is_file())
            self.assertTrue(bin_path.is_file())

            # Second adapter defers binary load for warm guest and uses sync-file-in during background pre-boot!
            writes_in = []

            class FakeStdinIn:
                def write(self, data):
                    writes_in.append(data)
                    return len(data)
                def flush(self):
                    pass
                def close(self):
                    pass

            fake_proc_in = mock.MagicMock()
            fake_proc_in.pid = 77782
            fake_proc_in.poll.return_value = None
            fake_proc_in.wait.return_value = 0
            fake_proc_in.stdin = FakeStdinIn()
            fake_proc_in.stdout = io.StringIO("SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\nsynced\n")

            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()), \
                 mock.patch.object(metal.MetalAdapter, "_can_use_warm_guest", return_value=True):
                adapter2 = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                with mock.patch.object(adapter2, "_can_use_warm_guest", return_value=True), \
                     mock.patch.dict(os.environ, {"AIAH_METAL_KVM_BIN": "/bin/true"}), \
                     mock.patch.object(metal.subprocess, "Popen", return_value=fake_proc_in):
                    self.assertIsNotNone(adapter2._deferred_prefix_bin)
                    t = adapter2.start_warm_guest_background()
                    self.assertIsNotNone(t)
                    t.join(timeout=5)
                    self.assertIs(adapter2._warm_proc, fake_proc_in)
                    self.assertIsNone(adapter2._deferred_prefix_bin)
                    self.assertEqual(len(writes_in), 1)
                    self.assertTrue(writes_in[0].startswith(f"sync-file-in 144 {bin_path}\n"))
                    self.assertTrue(writes_in[0].endswith("\nend\n"))
            finally:
                adapter2.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)
            shutil.rmtree(cache_dir, ignore_errors=True)

    def test_tokenizer_process_dedupes_repeat_template_static_probe_and_batch_hints(self):
        ops = []

        class FakeTokProc(metal.TokenizerProcess):
            def __init__(self):
                self.lock = threading.Lock()
                self.child = None

            def request(self, payload):
                op = payload["op"]
                ops.append(op)
                if op == "apply-template":
                    return {"prompt": "<|im_start|>assistant\n<think>\n"}
                if op == "prompt-tokens":
                    return {"tokens": [10, 20, 30, 40, 50]}
                if op == "tokenize":
                    # Return 2 fragments separated by ENDOFTEXT_TOKEN_ID (248044).
                    parts = payload["content"].split("<|endoftext|>")
                    out = []
                    for idx, _ in enumerate(parts):
                        if idx:
                            out.append(metal.ENDOFTEXT_TOKEN_ID)
                        out.extend([100 + idx, 200 + idx, 300 + idx])
                    return {"tokens": out}
                raise AssertionError(f"unexpected op {op}")

            def close(self):
                pass

        adapter = metal.MetalAdapter("/tmp/guest", FakeTokProc())
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        # First prompt_tokens runs apply-template + prompt-tokens (2 IPCs).
        t1 = adapter.prompt_tokens(msgs)
        self.assertEqual(t1, [10, 20, 30, 40, 50])
        self.assertEqual(ops, ["apply-template", "prompt-tokens"])
        # Exact repeat (e.g. /input_tokens -> /chat/completions) runs 0 IPCs!
        t2 = adapter.prompt_tokens(msgs)
        self.assertEqual(t2, [10, 20, 30, 40, 50])
        self.assertEqual(ops, ["apply-template", "prompt-tokens"])

        # Static probe caches probe tokens so second call uses 0 IPCs.
        ops.clear()
        adapter.static_prefix_checkpoint(msgs, full_tokens=list(range(40)))
        self.assertTrue(adapter._last_static_probe_used_ipc)
        self.assertEqual(ops, ["apply-template", "prompt-tokens"])
        ops.clear()
        adapter.static_prefix_checkpoint(msgs, full_tokens=list(range(40)))
        self.assertFalse(adapter._last_static_probe_used_ipc)
        self.assertEqual(ops, [])

        # Batch hint tokenization runs 1 tokenize IPC for multiple fragments!
        ops.clear()
        fmt = {
            "type": "json_schema",
            "json_schema": {
                "name": "r",
                "schema": {
                    "type": "object",
                    "properties": {"v": {"enum": ["a", "b"]}},
                },
            },
        }
        adapter._prepare_draft_hints(fmt, [], "auto")
        self.assertEqual(ops, ["tokenize"])
        self.assertGreaterEqual(len(adapter._active_draft_hints), 2)

    def test_draft_model_auto_detect_disable_override_and_kvm_wiring(self):
        guest_dir = tempfile.mkdtemp(prefix="aiah-draft-guest-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-draft-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        draft_path = pathlib.Path(guest_dir, "draft.gguf")
        draft_bytes = 123456
        draft_path.write_bytes(b"\x00" * draft_bytes)
        try:
            # 1. Auto-detects <guest_dir>/draft.gguf and passes --draft-fd, --draft-bytes, pass_fds, and draft_bytes= cmdline.
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path
                )
            try:
                self.assertEqual(adapter.draft_model_path, str(draft_path))
                captured = {}

                def fake_popen(args, **kwargs):
                    captured["args"] = list(args)
                    captured["pass_fds"] = tuple(kwargs.get("pass_fds", ()))
                    # Both fds must be open during Popen.
                    for fd in captured["pass_fds"]:
                        self.assertGreaterEqual(os.fstat(fd).st_size, 0)
                    proc = mock.MagicMock()
                    proc.pid = 77790
                    proc.poll.return_value = None
                    proc.wait.return_value = 0
                    proc.stdin = io.StringIO()
                    proc.stdout = io.StringIO(
                        "SMP workers ready: 4\n"
                        "ISA: avx512-vnni\n"
                        "guest-ready\n"
                        "spec-stats 2 5\n"
                        "draft-stats 7 14 21\n"
                        "token 11\n"
                        "token 22\n"
                        "request-done\n"
                    )
                    return proc

                with mock.patch.object(adapter, "_can_use_warm_guest", return_value=True), \
                     mock.patch.dict(os.environ, {"AIAH_METAL_KVM_BIN": "/bin/true"}), \
                     mock.patch.object(metal.subprocess, "Popen", side_effect=fake_popen):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        out = adapter.generate([1, 2, 3], 2)
                    self.assertEqual(out, [11, 22])

                args = captured["args"]
                self.assertIn("--draft-fd", args)
                self.assertIn("--draft-bytes", args)
                draft_fd_arg = int(args[args.index("--draft-fd") + 1])
                draft_bytes_arg = int(args[args.index("--draft-bytes") + 1])
                self.assertEqual(draft_bytes_arg, draft_bytes)
                self.assertEqual(len(captured["pass_fds"]), 2)
                self.assertEqual(captured["pass_fds"][1], draft_fd_arg)
                cmdline = args[args.index("--cmdline") + 1]
                self.assertIn(f"draft_bytes={draft_bytes}", cmdline.split())
                # Verify draft_fd was closed cleanly after Popen.
                with self.assertRaises(OSError):
                    os.fstat(draft_fd_arg)

                telemetry = json.loads(
                    [l for l in buf.getvalue().splitlines() if l.startswith("metal-generation ")][0]
                    .removeprefix("metal-generation ")
                )
                self.assertEqual(telemetry["draft_events"], 7)
                self.assertEqual(telemetry["draft_accepted"], 14)
                self.assertEqual(telemetry["draft_drafted"], 21)
                # Ensure spec_events/spec_accepted_drafts are not double-counted by draft-stats.
                self.assertEqual(telemetry["spec_events"], 2)
                self.assertEqual(telemetry["spec_accepted_drafts"], 5)
            finally:
                adapter.close()

            # 2. AIAH_METAL_DISABLE_DRAFT=true disables auto-detection and omits draft flags/cmdline.
            with mock.patch.dict(os.environ, {"AIAH_METAL_DISABLE_DRAFT": "true", "AIAH_METAL_KVM_BIN": "/bin/true"}):
                with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                    disabled_adapter = metal.MetalAdapter(
                        guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path
                    )
                try:
                    self.assertIsNone(disabled_adapter.draft_model_path)
                    captured_disabled = {}

                    def fake_popen_disabled(args, **kwargs):
                        captured_disabled["args"] = list(args)
                        captured_disabled["pass_fds"] = tuple(kwargs.get("pass_fds", ()))
                        proc = mock.MagicMock()
                        proc.pid = 77791
                        proc.poll.return_value = None
                        proc.wait.return_value = 0
                        proc.stdin = io.StringIO()
                        proc.stdout = io.StringIO(
                            "SMP workers ready: 4\n"
                            "ISA: avx512-vnni\n"
                            "guest-ready\n"
                            "token 11\n"
                            "request-done\n"
                        )
                        return proc

                    with mock.patch.object(disabled_adapter, "_can_use_warm_guest", return_value=True), \
                         mock.patch.object(metal.subprocess, "Popen", side_effect=fake_popen_disabled):
                        buf2 = io.StringIO()
                        with contextlib.redirect_stdout(buf2):
                            self.assertEqual(disabled_adapter.generate([1, 2, 3], 1), [11])

                    self.assertNotIn("--draft-fd", captured_disabled["args"])
                    self.assertNotIn("--draft-bytes", captured_disabled["args"])
                    self.assertEqual(len(captured_disabled["pass_fds"]), 1)
                    cmdline2 = captured_disabled["args"][captured_disabled["args"].index("--cmdline") + 1]
                    self.assertNotIn("draft_bytes=", cmdline2)
                    telemetry2 = json.loads(
                        [l for l in buf2.getvalue().splitlines() if l.startswith("metal-generation ")][0]
                        .removeprefix("metal-generation ")
                    )
                    self.assertNotIn("draft_events", telemetry2)
                    self.assertNotIn("draft_accepted", telemetry2)
                    self.assertNotIn("draft_drafted", telemetry2)
                finally:
                    disabled_adapter.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)

    def test_draft_stats_parsed_during_early_stop_drain(self):
        guest_dir = tempfile.mkdtemp(prefix="aiah-draft-drain-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-draft-drain-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path
                )
            try:
                fake_proc = mock.MagicMock()
                fake_proc.pid = 77792
                fake_proc.poll.return_value = None
                fake_proc.wait.return_value = 0
                fake_proc.stdin = io.StringIO()
                fake_proc.stdout = io.StringIO(
                    "SMP workers ready: 4\n"
                    "ISA: avx512-vnni\n"
                    "guest-ready\n"
                    "token 11\n"
                    "draft-stats 3 6 9\n"
                    "request-done\n"
                )
                with mock.patch.object(adapter, "_can_use_warm_guest", return_value=True), \
                     mock.patch.dict(os.environ, {"AIAH_METAL_KVM_BIN": "/bin/true"}), \
                     mock.patch.object(metal.subprocess, "Popen", return_value=fake_proc):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        out = adapter.generate([1, 2, 3], 4, on_token=lambda toks: len(toks) >= 1)
                    self.assertEqual(out, [11])
                telemetry = json.loads(
                    [l for l in buf.getvalue().splitlines() if l.startswith("metal-generation ")][0]
                    .removeprefix("metal-generation ")
                )
                self.assertEqual(telemetry["draft_events"], 3)
                self.assertEqual(telemetry["draft_accepted"], 6)
                self.assertEqual(telemetry["draft_drafted"], 9)
            finally:
                adapter.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)

    def test_qwen_ram_slot_offsets_match_kernel_layout_and_persist_multi_slot_round_trip(self):
        # Verify exact byte offsets against scripts/boot/metal/kernel/qwen35.c:
        #   qwen_total_cache_bytes(ctx) =
        #     8*2*ctx*1024*2 + 3*(48MiB + 2.25MiB) + 16*ctx*4 + 2*(24*12*8192*4)
        #   ram_slot_kv[s] = CACHE_STORAGE_BASE + qwen_total_cache_bytes(ctx) + s * 86_245_376
        #   ram_slot_dn[s] = ram_slot_kv[s] + 33_554_432
        ctx = metal.DEFAULT_CONTEXT
        expected_kv = 8 * 2 * ctx * 1024 * 2
        expected_dn = (24 * 32 * 128 * 128 + 24 * 3 * 8192) * 4
        expected_attn_scores = 16 * ctx * 4
        expected_spec_qkv = 24 * 12 * 8192 * 4
        expected_total = expected_kv + expected_dn * 3 + expected_attn_scores + expected_spec_qkv * 2
        self.assertEqual(metal.LOCAL_CHECKPOINT_BYTES, expected_dn)
        self.assertEqual(metal.QWEN_RAM_SLOT_KV_BYTES, 8 * 2 * 1024 * 1024 * 2)
        self.assertEqual(metal.QWEN_RAM_SLOT_BYTES, 33_554_432 + expected_dn)
        self.assertEqual(metal.qwen_total_cache_bytes(ctx), expected_total)
        self.assertEqual(metal.qwen_ram_slot_storage_offset(ctx, 1), expected_total)
        self.assertEqual(
            metal.qwen_ram_slot_storage_offset(ctx, 2),
            expected_total + metal.QWEN_RAM_SLOT_BYTES,
        )
        self.assertEqual(
            metal.qwen_ram_slot_storage_offset(ctx, 8),
            expected_total + 7 * metal.QWEN_RAM_SLOT_BYTES,
        )
        self.assertIsNone(metal.qwen_ram_slot_storage_offset(ctx, 0))
        self.assertIsNone(metal.qwen_ram_slot_storage_offset(ctx, 9))
        # Fits cleanly inside CACHE_ALIAS_BYTES even at max CONTEXT (32768).
        self.assertIsNotNone(metal.qwen_ram_slot_storage_offset(metal.CONTEXT, 8))

        guest_dir = tempfile.mkdtemp(prefix="aiah-multislot-guest-")
        cache_dir = tempfile.mkdtemp(prefix="aiah-multislot-cache-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-multislot-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter1 = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=ctx, model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                static_a = [100 + i for i in range(128)]
                req_a = static_a + [2000 + i for i in range(160)]  # 288 -> full_save=272, static=128
                static_b = [3000 + i for i in range(192)]
                req_b = static_b + [4000 + i for i in range(32)]  # 224 -> full_save=208 (<272), static=192
                static_c = [5000 + i for i in range(144)]
                req_c = static_c + [6000 + i for i in range(80)]  # 224 -> full_save=208 (<272), static=144

                storage_base = adapter1.checkpoint_marker_offset + metal.PAGE_BYTES
                # Seed recognizable patterns in RAM slot 4 (static_b).
                slot4_base = storage_base + metal.qwen_ram_slot_storage_offset(ctx, 4)
                slot4_kv_pattern = bytes([0xB4]) * (192 * 256 * 2)
                slot4_dn_pattern = b"SLOT4-DN-STATE!!" * (metal.LOCAL_CHECKPOINT_BYTES // 16)
                for idx in range(64):
                    metal._pwrite_all(adapter1.high_ram_fd, slot4_kv_pattern, slot4_base + idx * (1024 * 256 * 2))
                metal._pwrite_all(adapter1.high_ram_fd, slot4_dn_pattern, slot4_base + metal.QWEN_RAM_SLOT_KV_BYTES)

                with mock.patch.object(adapter1, "_can_use_warm_guest", return_value=True):
                    # Call 1 (no tools): persists Slot 0 (272) and skips persisting static RAM slot 2
                    # because static_a (128) is already a prefix of Slot 0's persisted 272 tokens.
                    self.assertEqual(adapter1._prefix_plan(req_a, static_checkpoint=128), (0, 272))
                    self.assertEqual(adapter1._pending_save_ram_slot, 1)
                    self.assertEqual(adapter1._pending_save_ram_slot_2, 2)
                    self.assertEqual(adapter1._pending_static_ram_slot, 2)
                    adapter1.prefix_machine.mark_started()
                    adapter1.prefix_machine.mark_saved()
                    adapter1._commit_prefix_cache()
                    self.assertFalse((pathlib.Path(cache_dir) / "prefix-slot-2.bin").exists())

                    # Call 3 (# Tools, shorter than Slot 0): persists distinct static RAM slot 4 (192).
                    self.assertEqual(adapter1._prefix_plan(req_b, static_checkpoint=192), (0, 208))
                    self.assertEqual(adapter1._pending_save_ram_slot, 3)
                    self.assertEqual(adapter1._pending_save_ram_slot_2, 4)
                    self.assertEqual(adapter1._pending_static_ram_slot, 4)
                    adapter1.prefix_machine.mark_started()
                    adapter1.prefix_machine.mark_saved()
                    adapter1._commit_prefix_cache()
            finally:
                adapter1.close()

            slots_json = json.loads((pathlib.Path(cache_dir) / "prefix-cache-slots.json").read_text(encoding="utf-8"))
            self.assertEqual(slots_json["abi"], metal.PREFIX_CACHE_ABI)
            self.assertEqual([s["slot"] for s in slots_json["slots"]], [4])
            self.assertFalse((pathlib.Path(cache_dir) / "prefix-slot-2.bin").exists())
            self.assertTrue((pathlib.Path(cache_dir) / "prefix-slot-4.bin").is_file())

            # Verify exact byte reload into high_ram_fd when non-warm adapter reads prefix-slot-4.bin.
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter_cold = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=ctx, model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                storage_base_cold = adapter_cold.checkpoint_marker_offset + metal.PAGE_BYTES
                slot4_base_cold = storage_base_cold + metal.qwen_ram_slot_storage_offset(ctx, 4)
                self.assertEqual(
                    metal._pread_exact(adapter_cold.high_ram_fd, 192 * 256 * 2, slot4_base_cold),
                    slot4_kv_pattern,
                )
                self.assertEqual(
                    metal._pread_exact(
                        adapter_cold.high_ram_fd,
                        metal.LOCAL_CHECKPOINT_BYTES,
                        slot4_base_cold + metal.QWEN_RAM_SLOT_KV_BYTES,
                    ),
                    slot4_dn_pattern,
                )
            finally:
                adapter_cold.close()

            # Fresh warm adapter loads Slot 0 + RAM slot 4 via sync-file-in on warm boot!
            writes_in = []

            class FakeStdinIn:
                def write(self, data):
                    writes_in.append(data)
                    return len(data)
                def flush(self):
                    pass
                def close(self):
                    pass

            fake_proc = mock.MagicMock()
            fake_proc.pid = 77795
            fake_proc.poll.return_value = None
            fake_proc.wait.return_value = 0
            fake_proc.stdin = FakeStdinIn()
            # 1 synced for Slot 0 + 1 synced for RAM slot 4.
            fake_proc.stdout = io.StringIO("SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\nsynced\nsynced\n")

            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()), \
                 mock.patch.object(metal.MetalAdapter, "_can_use_warm_guest", return_value=True):
                adapter2 = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=ctx, model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                self.assertEqual([item[0] for item in adapter2._deferred_ram_slot_bins], [4])
                with mock.patch.object(adapter2, "_can_use_warm_guest", return_value=True), \
                     mock.patch.dict(os.environ, {"AIAH_METAL_KVM_BIN": "/bin/true"}), \
                     mock.patch.object(metal.subprocess, "Popen", return_value=fake_proc):
                    adapter2._ensure_warm_guest()
                    self.assertEqual(len(writes_in), 2)
                    self.assertTrue(writes_in[0].startswith(f"sync-file-in 272 {pathlib.Path(cache_dir) / 'prefix-cache.bin'}\n"))
                    self.assertTrue(writes_in[1].startswith(f"sync-file-in 0 {pathlib.Path(cache_dir) / 'prefix-slot-4.bin'}\n"))
                    self.assertEqual(adapter2._deferred_ram_slot_bins, [])

                    # Instant warm RAM slot hit on Call 3 (# Tools static_b)!
                    self.assertEqual(adapter2._prefix_plan(static_b + [8881, 8882]), (192, 192))
                    self.assertEqual(adapter2._pending_reuse_slot, 4)
                    adapter2.prefix_machine.mark_started()
                    adapter2.prefix_machine.mark_saved()
                    adapter2._commit_prefix_cache()

                    # Persisting a 2nd distinct static slot evicts slot 4 (PERSISTENT_RAM_SLOT_LIMIT == 1) and removes its bin file.
                    fake_proc.stdout = io.StringIO("synced\n")
                    self.assertEqual(adapter2._prefix_plan(req_c, static_checkpoint=144), (0, 208))
                    evict_slot = adapter2._pending_static_ram_slot
                    self.assertGreater(evict_slot, 0)
                    adapter2.prefix_machine.mark_started()
                    adapter2.prefix_machine.mark_saved()
                    adapter2._commit_prefix_cache()
                    self.assertFalse((pathlib.Path(cache_dir) / "prefix-slot-4.bin").exists())
                    slots_after = json.loads((pathlib.Path(cache_dir) / "prefix-cache-slots.json").read_text(encoding="utf-8"))
                    self.assertEqual(len(slots_after["slots"]), metal.PERSISTENT_RAM_SLOT_LIMIT)
                    self.assertEqual(metal.PERSISTENT_RAM_SLOT_LIMIT, 1)
                    self.assertEqual([s["slot"] for s in slots_after["slots"]], [evict_slot])
            finally:
                adapter2.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)
            shutil.rmtree(cache_dir, ignore_errors=True)

    def test_start_warm_guest_overlaps_tokenizer_init(self):
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-overlap-model-")
        os.ftruncate(model_fd, 4096)
        os.close(model_fd)
        events = []
        try:
            def fake_start_warm(self):
                events.append("warm-start")
                return None

            def fake_tokenizer(executable, model):
                events.append("tokenizer-init")
                return mock.MagicMock()

            with mock.patch.object(metal.MetalAdapter, "start_warm_guest_background", fake_start_warm), \
                 mock.patch.object(metal, "TokenizerProcess", side_effect=fake_tokenizer):
                adapter = metal.MetalAdapter(
                    "unused",
                    "unused-tokenizer",
                    context=metal.DEFAULT_CONTEXT,
                    model=model_path,
                    start_warm_guest=True,
                )
            adapter.close()
            self.assertEqual(events, ["warm-start", "tokenizer-init"])
        finally:
            os.unlink(model_path)

    def test_download_model_keep_alive_also_and_range0_ready(self):
        import hashlib
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        dl_spec = importlib.util.spec_from_file_location(
            "download_model", ROOT / "scripts/smolmaxxing/download-model.py",
        )
        dl = importlib.util.module_from_spec(dl_spec)
        dl_spec.loader.exec_module(dl)

        data_a = b"A" * 64 + b"B" * 64 + b"C" * 30
        data_b = b"X" * 64 + b"Y" * 20
        files = {"/model-a.gguf": data_a, "/model-b.gguf": data_b}
        conn_ids = set()
        req_order = []
        lock = threading.Lock()

        class RangeHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_HEAD(self):
                if self.path not in files:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(files[self.path])))
                self.end_headers()

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                payload = files.get(path)
                if payload is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                rng = self.headers.get("Range", "")
                m = metal.re.fullmatch(r"bytes=(\d+)-(\d+)", rng)
                start, end = int(m.group(1)), int(m.group(2))
                chunk = payload[start:end + 1]
                with lock:
                    conn_ids.add(self.client_address)
                    req_order.append((path, start))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(chunk)

        def write_pin(path, filename, data):
            bounds = [(s, min(s + 64, len(data))) for s in range(0, len(data), 64)]
            digests = [hashlib.sha256(data[s:e]).hexdigest() for s, e in bounds]
            lines = [
                "test/repo",
                "a" * 40,
                filename,
                hashlib.sha256(data).hexdigest(),
                str(len(data)),
                "ranges 64 1",
                *digests,
            ]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        work = pathlib.Path(tempfile.mkdtemp(prefix="aiah-dl-keepalive-"))
        server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            port = server.server_port
            pin_a = work / "a.pin"
            pin_b = work / "b.pin"
            out_a = work / "a.gguf"
            out_b = work / "b.gguf"
            ready_file = work / "range0.ready"
            write_pin(pin_a, "model-a.gguf", data_a)
            write_pin(pin_b, "model-b.gguf", data_b)

            def fake_resolve(url, pool=None):
                name = url.rsplit("/", 1)[-1]
                return f"http://127.0.0.1:{port}/{name}"

            with mock.patch.object(dl, "resolve_download_url", side_effect=fake_resolve):
                dl.download(
                    pin_a,
                    out_a,
                    group_ranges=1,
                    also=[(out_b, pin_b)],
                    range0_ready=ready_file,
                )
            self.assertEqual(out_a.read_bytes(), data_a)
            self.assertEqual(out_b.read_bytes(), data_b)
            self.assertTrue(ready_file.is_file())
            # Single worker reused ONE TCP keep-alive connection across all 5 HTTP range requests!
            self.assertEqual(len(req_order), 5)
            self.assertEqual(req_order[0], ("/model-a.gguf", 0))
            self.assertEqual(len(conn_ids), 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            shutil.rmtree(work, ignore_errors=True)

    def test_publish_oci_deterministic_tar_manifest_and_layer1_head_skip(self):
        work = pathlib.Path(tempfile.mkdtemp(prefix="aiah-publish-oci-"))
        try:
            (work / "aiah-metal.elf").write_bytes(b"\x7fELF" + b"\x01" * 128)
            (work / "LICENSE").write_text("MIT\n", encoding="utf-8")
            (work / "LICENSE-llama").write_text("MIT-llama\n", encoding="utf-8")
            (work / "LICENSE-smolmaxxing").write_text("MIT-smol\n", encoding="utf-8")
            model_sha = "a" * 64
            (work / "model.sha256").write_text(model_sha + "\n", encoding="utf-8")
            (work / "aiah-metal-tokenizer").write_bytes(b"#!/bin/sh\necho tok\n")

            script = str(ROOT / "scripts/boot/metal/publish-oci.mts")
            node_code = f"""
import assert from 'node:assert/strict'
import {{ gunzipSync }} from 'node:zlib'
import {{ buildOciImageFromGuestDir, publishOciImage }} from {json.dumps(script)}

const dir = {json.dumps(str(work))}
const labels = {{
  'org.opencontainers.image.source': 'https://github.com/aiahpkg/aiah',
  'org.opencontainers.image.revision': 'deadbeef',
}}
const b1 = await buildOciImageFromGuestDir(dir, labels)
const b2 = await buildOciImageFromGuestDir(dir, labels)
// 100% deterministic gzip + tar + config + manifest digests.
assert.equal(b1.manifestDigest, b2.manifestDigest)
assert.equal(b1.layers.length, 2)
assert.equal(b1.layers[0].descriptor.digest, b2.layers[0].descriptor.digest)
assert.equal(b1.layers[1].descriptor.digest, b2.layers[1].descriptor.digest)
// Verify ustar checksum on every header in both layers.
for (const layer of b1.layers) {{
  const tar = gunzipSync(layer.gzipBytes)
  assert.equal(tar.length % 512, 0)
  let off = 0
  let entries = 0
  while (off + 512 <= tar.length) {{
    const hdr = tar.subarray(off, off + 512)
    if (hdr.every(b => b === 0)) break
    const stored = Number.parseInt(hdr.subarray(148, 154).toString('ascii'), 8)
    let sum = 0
    for (let i = 0; i < 512; i++) sum += (i >= 148 && i < 156) ? 0x20 : hdr[i]
    assert.equal(sum, stored)
    const size = Number.parseInt(hdr.subarray(124, 135).toString('ascii'), 8)
    entries++
    off += 512 + Math.ceil(size / 512) * 512
  }}
  assert.ok(entries > 0)
}}

// Mock GHCR fetch where Layer 1 already exists (HEAD 200) -> skipped!
const seen = []
const fakeFetch = async (url, init = {{}}) => {{
  const method = init.method ?? 'GET'
  seen.push([method, String(url)])
  if (String(url).includes('/token?')) {{
    return new Response(JSON.stringify({{ token: 'tok123' }}), {{ status: 200 }})
  }}
  if (method === 'HEAD') {{
    const hitLayer1 = String(url).endsWith(b1.layers[1].descriptor.digest)
    return new Response(null, {{ status: hitLayer1 ? 200 : 404 }})
  }}
  if (method === 'POST' && String(url).endsWith('/blobs/uploads/')) {{
    return new Response(null, {{ status: 202, headers: {{ Location: '/v2/aiahpkg/aiah-llama/blobs/uploads/uuid-1' }} }})
  }}
  if (method === 'PUT' && String(url).includes('/blobs/uploads/')) {{
    return new Response(null, {{ status: 201 }})
  }}
  if (method === 'PUT' && String(url).endsWith('/manifests/gemma-metal')) {{
    return new Response(null, {{ status: 201, headers: {{ 'Docker-Content-Digest': b1.manifestDigest }} }})
  }}
  throw new Error('Unexpected fetch: ' + method + ' ' + url)
}}

const res = await publishOciImage({{
  guestDir: dir,
  repo: 'aiahpkg/aiah-llama',
  tag: 'gemma-metal',
  token: 'ghs_test',
  actor: 'tester',
  labels,
  fetchImpl: fakeFetch,
}})
assert.deepEqual(res.skippedLayers, [1])
assert.equal(res.digest, b1.manifestDigest)
const fields = res.pin.split(' ')
assert.equal(fields.length, 4)
assert.equal(fields[0], 'ghcr.io/aiahpkg/aiah-llama@' + b1.manifestDigest)
assert.equal(fields[2], {json.dumps(model_sha)})
// Only config + Layer 0 should have been PUT to /blobs/uploads/ (Layer 1 skipped!).
const blobPuts = seen.filter(([m, u]) => m === 'PUT' && u.includes('/blobs/uploads/'))
assert.equal(blobPuts.length, 2)
console.log('publish-oci-ok')
"""
            proc = metal.subprocess.run(
                ["node", "--input-type=module", "-e", node_code],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("publish-oci-ok", proc.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_mtp_bin_auto_detect_precedence_and_disable_override(self):
        guest_dir = tempfile.mkdtemp(prefix="aiah-mtp-guest-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-mtp-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        mtp_path = pathlib.Path(guest_dir, "mtp.bin")
        draft_path = pathlib.Path(guest_dir, "draft.gguf")
        mtp_bytes = 65536
        draft_bytes = 123456
        mtp_path.write_bytes(b"MTP1" + b"\x00" * (mtp_bytes - 4))
        draft_path.write_bytes(b"GGUF" + b"\x00" * (draft_bytes - 4))
        try:
            # 1. mtp.bin takes precedence over draft.gguf and wires --draft-fd / --draft-bytes / draft_bytes=.
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path
                )
            try:
                self.assertEqual(adapter.draft_model_path, str(mtp_path))
                captured = {}

                def fake_popen(args, **kwargs):
                    captured["args"] = list(args)
                    captured["pass_fds"] = tuple(kwargs.get("pass_fds", ()))
                    proc = mock.MagicMock()
                    proc.pid = 77798
                    proc.poll.return_value = None
                    proc.wait.return_value = 0
                    proc.stdin = io.StringIO()
                    proc.stdout = io.StringIO(
                        "SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\ntoken 11\nrequest-done\n"
                    )
                    return proc

                with mock.patch.object(adapter, "_can_use_warm_guest", return_value=True), \
                     mock.patch.dict(os.environ, {"AIAH_METAL_KVM_BIN": "/bin/true"}), \
                     mock.patch.object(metal.subprocess, "Popen", side_effect=fake_popen):
                    self.assertEqual(adapter.generate([1, 2, 3], 1), [11])

                args = captured["args"]
                self.assertEqual(int(args[args.index("--draft-bytes") + 1]), mtp_bytes)
                self.assertIn(f"draft_bytes={mtp_bytes}", args[args.index("--cmdline") + 1].split())
            finally:
                adapter.close()

            # 2. AIAH_METAL_DISABLE_DRAFT=true disables mtp.bin auto-detection.
            with mock.patch.dict(os.environ, {"AIAH_METAL_DISABLE_DRAFT": "true"}):
                with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                    disabled = metal.MetalAdapter(
                        guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path
                    )
                try:
                    self.assertIsNone(disabled.draft_model_path)
                finally:
                    disabled.close()

            # 3. Falls back to draft.gguf when mtp.bin is absent.
            mtp_path.unlink()
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                fallback = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path
                )
            try:
                self.assertEqual(fallback.draft_model_path, str(draft_path))
            finally:
                fallback.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)

    def test_persistent_ram_slot_deduplicates_slot0_prefix_and_prunes_stale_cache(self):
        ctx = metal.DEFAULT_CONTEXT
        guest_dir = tempfile.mkdtemp(prefix="aiah-dedup-guest-")
        cache_dir = tempfile.mkdtemp(prefix="aiah-dedup-cache-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-dedup-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        try:
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter1 = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=ctx, model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                # Call 1 (review): 560 tokens -> Slot 0 persists 544 tokens, static=496 is a prefix of Slot 0.
                review_static = [100 + i for i in range(496)]
                review_req = review_static + [9000 + i for i in range(64)]  # 560 -> full_save=544
                # Call 3 (# Tools): 256 tokens -> static=240 is distinct from Slot 0.
                tools_static = [5000 + i for i in range(240)]
                tools_req = tools_static + [7000 + i for i in range(16)]  # 256 -> full_save=240

                with mock.patch.object(adapter1, "_can_use_warm_guest", return_value=True):
                    self.assertEqual(adapter1._prefix_plan(review_req, static_checkpoint=496), (0, 544))
                    adapter1.prefix_machine.mark_started()
                    adapter1.prefix_machine.mark_saved()
                    adapter1._commit_prefix_cache()

                    # Slot 0 persisted 544 tokens; Call 1's 496-token static RAM slot MUST NOT be persisted!
                    self.assertEqual(adapter1.persistent_checkpoint, 544)
                    self.assertTrue((pathlib.Path(cache_dir) / "prefix-cache.bin").is_file())
                    self.assertFalse((pathlib.Path(cache_dir) / "prefix-cache-slots.json").exists())
                    self.assertEqual(list(pathlib.Path(cache_dir).glob("prefix-slot-*.bin")), [])

                    # Distinct # Tools static template (240 tokens) IS persisted in 1 RAM slot.
                    self.assertEqual(adapter1._prefix_plan(tools_req, static_checkpoint=240), (0, 240))
                    tools_slot = adapter1._pending_static_ram_slot
                    self.assertGreater(tools_slot, 0)
                    adapter1.prefix_machine.mark_started()
                    adapter1.prefix_machine.mark_saved()
                    adapter1._commit_prefix_cache()

                    slot_files = list(pathlib.Path(cache_dir).glob("prefix-slot-*.bin"))
                    self.assertEqual([p.name for p in slot_files], [f"prefix-slot-{tools_slot}.bin"])
            finally:
                adapter1.close()

            # Simulate an older bloated cache containing BOTH a redundant Slot-0 prefix slot (slot 2)
            # AND the distinct # Tools slot -> loading must skip slot 2, load # Tools, and prune slot 2!
            slots_json_path = pathlib.Path(cache_dir) / "prefix-cache-slots.json"
            existing = json.loads(slots_json_path.read_text(encoding="utf-8"))
            redundant_slot_id = 2 if existing["slots"][0]["slot"] != 2 else 3
            redundant_bin = pathlib.Path(cache_dir) / f"prefix-slot-{redundant_slot_id}.bin"
            # Exact expected byte size for 496-token RAM slot.
            redundant_size = 64 * (496 * 256 * 2) + metal.LOCAL_CHECKPOINT_BYTES
            with open(redundant_bin, "wb") as f:
                f.truncate(redundant_size)
            existing["slots"].insert(0, {
                "slot": redundant_slot_id,
                "checkpoint": 496,
                "tokens": review_static,
            })
            slots_json_path.write_text(json.dumps(existing), encoding="utf-8")

            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()), \
                 mock.patch.object(metal.MetalAdapter, "_can_use_warm_guest", return_value=True):
                adapter2 = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=ctx, model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                self.assertEqual([item[0] for item in adapter2._deferred_ram_slot_bins], [tools_slot])
                self.assertFalse(redundant_bin.exists())
                pruned = json.loads(slots_json_path.read_text(encoding="utf-8"))
                self.assertEqual([s["slot"] for s in pruned["slots"]], [tools_slot])
            finally:
                adapter2.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)
            shutil.rmtree(cache_dir, ignore_errors=True)

    def test_prefix_v4_abi_and_mtp_cache_layout_slices(self):
        self.assertEqual(metal.PREFIX_CACHE_ABI, "qwen35-4b-q6_k-prefix-v4")
        for ctx in (4096, 32768):
            layout = metal.mtp_cache_layout(ctx)
            self.assertIsNotNone(layout)
            self.assertEqual(layout["meta"], 0)
            self.assertEqual(layout["target_h"], 128)
            for key in ("meta", "target_h", "kv_k", "kv_v", "attn_scores", "dyn_rows", "dyn_ids", "dyn_bitmap"):
                self.assertEqual(layout[key] % 64, 0)
            self.assertEqual(len(layout["ram_slots"]), metal.MTP_RAM_CACHE_SLOTS)
            for kv_off, lh_off in layout["ram_slots"]:
                self.assertEqual(kv_off % 64, 0)
                self.assertEqual(lh_off % 64, 0)
            self.assertLessEqual(layout["end"], metal.MTP_DRAFT_CACHE_BYTES)

        slot0_544 = metal.mtp_slot0_slices(32768, 544)
        self.assertEqual(len(slot0_544), 10)
        self.assertEqual(slot0_544[0], (0, 16))
        self.assertEqual(sum(length for _, length in slot0_544), 16 + 8 * 543 * 512 + 5120)

        ram5_240 = metal.mtp_ram_slot_slices(32768, 5, 240)
        self.assertEqual(len(ram5_240), 11)
        # Non-clobbering header slices: [0..7] magic/version + [48..55] ram_slots[4] only.
        self.assertEqual(ram5_240[0], (0, 8))
        self.assertEqual(ram5_240[1], (16 + 4 * 8, 8))
        self.assertEqual(sum(length for _, length in ram5_240), 16 + 8 * 239 * 512 + 5120)

    def test_prefix_v4_mtp_slot0_and_ram_slot_persist_hydrate_and_graceful_skip(self):
        ctx = metal.DEFAULT_CONTEXT
        guest_dir = tempfile.mkdtemp(prefix="aiah-mtp-v4-guest-")
        cache_dir = tempfile.mkdtemp(prefix="aiah-mtp-v4-cache-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-mtp-v4-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        pathlib.Path(guest_dir, "mtp.bin").write_bytes(b"MTP1" + b"\x00" * 4092)
        try:
            class FakeMtpWarmProc:
                def __init__(self, expected_tokens_by_prefix):
                    self.writes = []
                    self.expected_tokens = expected_tokens_by_prefix
                    self.replies = []
                    self.stdin = self
                    self.stdout = self
                    self._closed = False

                def poll(self):
                    return None

                def write(self, data):
                    self.writes.append(data)
                    if data.startswith("sync-out-batch\n"):
                        self.replies.append("synced\n")
                    elif data.startswith("sync-draft-out-slices "):
                        rest = data.removeprefix("sync-draft-out-slices ").strip()
                        parts = rest.split()
                        out_path = parts[0]
                        count = int(parts[1])
                        total_len = sum(int(parts[2 + 2 * i + 1]) for i in range(count))
                        toks = 544 if "mtp-cache.bin" in out_path else 240
                        hdr = metal.struct.pack(
                            "<4I",
                            metal.MTP_PERSIST_MAGIC,
                            metal.MTP_PERSIST_VERSION,
                            toks,
                            0,
                        )
                        with open(out_path, "wb") as handle:
                            handle.write(hdr + b"\xab" * (total_len - len(hdr)))
                        self.replies.append("synced\n")
                    elif data.startswith("quit"):
                        self._closed = True

                def flush(self):
                    pass

                def close(self):
                    self._closed = True

                def readline(self):
                    return self.replies.pop(0) if self.replies else ""

                def wait(self, timeout=None):
                    return 0

            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                adapter1 = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=ctx, model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                self.assertTrue(adapter1._mtp_active())
                fake_proc = FakeMtpWarmProc({"slot0": 544, "ram": 240})
                adapter1._warm_proc = fake_proc

                review_static = [100 + i for i in range(496)]
                review_req = review_static + [9000 + i for i in range(64)]  # 560 -> Slot 0 saves 544
                tools_static = [5000 + i for i in range(240)]
                tools_req = tools_static + [7000 + i for i in range(16)]    # 256 -> RAM slot saves 240

                with mock.patch.object(adapter1, "_can_use_warm_guest", return_value=True):
                    self.assertEqual(adapter1._prefix_plan(review_req, static_checkpoint=496), (0, 544))
                    adapter1.prefix_machine.mark_started()
                    adapter1.prefix_machine.mark_saved()
                    adapter1._commit_prefix_cache()

                    self.assertEqual(adapter1._prefix_plan(tools_req, static_checkpoint=240), (0, 240))
                    tools_slot = adapter1._pending_static_ram_slot
                    adapter1.prefix_machine.mark_started()
                    adapter1.prefix_machine.mark_saved()
                    adapter1._commit_prefix_cache()

                slot0_meta = json.loads((pathlib.Path(cache_dir) / "prefix-cache.json").read_text("utf-8"))
                self.assertEqual(slot0_meta["abi"], metal.PREFIX_CACHE_ABI)
                self.assertEqual(slot0_meta["mtp_file"], "mtp-cache.bin")
                self.assertEqual(slot0_meta["mtp_tokens"], 544)
                self.assertTrue((pathlib.Path(cache_dir) / "mtp-cache.bin").is_file())

                slots_meta = json.loads((pathlib.Path(cache_dir) / "prefix-cache-slots.json").read_text("utf-8"))
                self.assertEqual(slots_meta["slots"][0]["mtp_file"], f"mtp-slot-{tools_slot}.bin")
                self.assertEqual(slots_meta["slots"][0]["mtp_tokens"], 240)
                self.assertTrue((pathlib.Path(cache_dir) / f"mtp-slot-{tools_slot}.bin").is_file())
            finally:
                adapter1._warm_proc = None
                adapter1.close()

            # Fresh warm adapter loads BOTH prefix bins and MTP bins and issues sync-draft-in-slices.
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()), \
                 mock.patch.object(metal.MetalAdapter, "_can_use_warm_guest", return_value=True):
                adapter2 = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=ctx, model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                self.assertIsNotNone(adapter2._deferred_mtp_bin)
                self.assertEqual(adapter2._deferred_mtp_bin[1], 544)
                self.assertEqual(len(adapter2._deferred_mtp_slot_bins), 1)
                self.assertEqual(adapter2._deferred_mtp_slot_bins[0][0], tools_slot)

                writes_in = []

                class FakeBootProc:
                    def __init__(self):
                        self._lines = iter(["ISA: avx512-vnni\n", "guest-ready\n"])
                        self.stdin = self
                        self.stdout = self

                    def poll(self):
                        return None

                    def __iter__(self):
                        return self._lines

                    def write(self, data):
                        writes_in.append(data)

                    def flush(self):
                        pass

                    def close(self):
                        pass

                    def readline(self):
                        return "synced\n"

                    def wait(self, timeout=None):
                        return 0

                with mock.patch.dict(os.environ, {"AIAH_METAL_KVM_BIN": "/bin/true"}), \
                     mock.patch.object(metal.subprocess, "Popen", return_value=FakeBootProc()):
                    adapter2._ensure_warm_guest()

                self.assertEqual(len(writes_in), 4)
                self.assertTrue(writes_in[0].startswith("sync-file-in 544 "))
                self.assertTrue(writes_in[1].startswith("sync-file-in 0 "))
                self.assertTrue(
                    writes_in[2].startswith(
                        f"sync-draft-in-slices {pathlib.Path(cache_dir) / 'mtp-cache.bin'} 10 "
                    )
                )
                self.assertTrue(
                    writes_in[3].startswith(
                        f"sync-draft-in-slices {pathlib.Path(cache_dir) / f'mtp-slot-{tools_slot}.bin'} 11 "
                    )
                )
                self.assertIsNone(adapter2._deferred_mtp_bin)
                self.assertEqual(adapter2._deferred_mtp_slot_bins, [])
            finally:
                adapter2._warm_proc = None
                adapter2.close()

            # Missing/corrupt MTP companion file must gracefully skip MTP while keeping Slot 0 intact.
            (pathlib.Path(cache_dir) / "mtp-cache.bin").unlink()
            (pathlib.Path(cache_dir) / f"mtp-slot-{tools_slot}.bin").write_bytes(b"corrupt")
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()), \
                 mock.patch.object(metal.MetalAdapter, "_can_use_warm_guest", return_value=True):
                adapter3 = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=ctx, model=model_path,
                    prefix_cache_dir=cache_dir,
                )
            try:
                self.assertEqual(adapter3.persistent_checkpoint, 544)
                self.assertIsNotNone(adapter3._deferred_prefix_bin)
                self.assertIsNone(adapter3._deferred_mtp_bin)
                self.assertEqual(adapter3._deferred_mtp_slot_bins, [])
            finally:
                adapter3.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)
            shutil.rmtree(cache_dir, ignore_errors=True)

    def test_write_logits_zero_for_pure_greedy_sampler_and_one_for_nongreedy(self):
        guest_dir = tempfile.mkdtemp(prefix="aiah-wlogits-guest-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-wlogits-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        pathlib.Path(guest_dir, "aiah-metal.elf").write_bytes(b"\x7fELF")
        try:
            tok = mock.MagicMock(
                side_effect=lambda op, _payload=None: {"token": 42} if op == "sample" else {"ready": True}
            )
            with mock.patch.object(metal, "TokenizerProcess", return_value=tok):
                adapter = metal.MetalAdapter(
                    guest_dir, "unused-tokenizer", context=metal.DEFAULT_CONTEXT, model=model_path,
                )
            try:
                sampler_fd, sampler_path = tempfile.mkstemp(prefix="aiah-wlogits-sampler-")
                os.ftruncate(sampler_fd, metal.SAMPLER_BYTES)
                adapter._warm_sampler_fd = sampler_fd
                adapter._warm_sampler_path = sampler_path

                class FakeProc:
                    def __init__(self):
                        self.stdin = self
                        self.stdout = self
                        self.with_sampler = False

                    def poll(self):
                        return None

                    def __iter__(self):
                        if self.with_sampler:
                            return iter(["sample\n", "token 42\n", "request-done\n"])
                        return iter(["token 42\n", "request-done\n"])

                    def write(self, _data):
                        pass

                    def flush(self):
                        pass

                    def close(self):
                        pass

                    def readline(self):
                        return "request-done\n"

                    def wait(self, timeout=None):
                        return 0

                fake_proc = FakeProc()
                adapter._warm_proc = fake_proc
                cases = [
                    (None, 0),
                    ({"temperature": 0, "top_k": 1, "presence_penalty": 0, "frequency_penalty": 0}, 0),
                    ({"temperature": 0.7, "top_k": 40, "presence_penalty": 0, "frequency_penalty": 0}, 1),
                    ({"temperature": 0, "top_k": 1, "presence_penalty": 0.5, "frequency_penalty": 0}, 1),
                ]
                with mock.patch.object(adapter, "_can_use_warm_guest", return_value=True), \
                     mock.patch.object(adapter, "_ensure_warm_guest", return_value=fake_proc):
                    for sampler_cfg, expected_write_logits in cases:
                        fake_proc.with_sampler = sampler_cfg is not None
                        buf = io.StringIO()
                        with contextlib.redirect_stdout(buf):
                            adapter.generate([1, 2, 3], 1, sampler=sampler_cfg)
                        req = metal.struct.unpack(
                            "<13I",
                            metal._pread_exact(adapter._warm_sampler_fd, 52, metal.PERSISTENT_REQ_BYTES),
                        )
                        self.assertEqual(req[12], expected_write_logits, f"Failed for sampler={sampler_cfg}")
            finally:
                adapter._warm_proc = None
                adapter.close()
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)

    def test_wait_for_stage_file_orders_tokenizer_before_stage_and_pidfile_atomic(self):
        guest_dir = tempfile.mkdtemp(prefix="aiah-stage-guest-")
        model_fd, model_path = tempfile.mkstemp(prefix="aiah-stage-model-")
        os.ftruncate(model_fd, 8 * 1024 * 1024)
        os.close(model_fd)
        stage_file = os.path.join(guest_dir, ".staged-ready")
        pid_file = os.path.join(guest_dir, "nested", "serve.pid")
        try:
            metal._write_pidfile(pid_file)
            self.assertEqual(pathlib.Path(pid_file).read_text("utf-8"), f"{os.getpid()}\n")

            events = []

            def fake_tokenizer_init(_bin, _model):
                events.append(("tokenizer_started", os.path.exists(stage_file)))
                return mock.MagicMock()

            def release_stage():
                metal.time.sleep(0.05)
                pathlib.Path(guest_dir, "mtp.bin").write_bytes(b"MTP1" + b"\x00" * 60)
                events.append(("stage_written", True))
                pathlib.Path(stage_file).write_text("ok\n", encoding="utf-8")

            def fake_warm_start(self_adapter):
                events.append(("warm_started", self_adapter._mtp_active()))
                return None

            worker = threading.Thread(target=release_stage, daemon=True)
            worker.start()
            with mock.patch.object(metal, "TokenizerProcess", side_effect=fake_tokenizer_init), \
                 mock.patch.object(metal.MetalAdapter, "start_warm_guest_background", fake_warm_start):
                adapter = metal.MetalAdapter(
                    guest_dir,
                    "unused-tokenizer",
                    context=metal.DEFAULT_CONTEXT,
                    model=model_path,
                    start_warm_guest=True,
                    wait_for_stage_file=stage_file,
                    stage_wait_timeout=5.0,
                )
            worker.join(timeout=2.0)
            try:
                self.assertEqual(
                    events,
                    [
                        ("tokenizer_started", False),
                        ("stage_written", True),
                        ("warm_started", True),
                    ],
                )
                self.assertEqual(adapter.draft_model_path, os.path.join(guest_dir, "mtp.bin"))
            finally:
                adapter.close()

            # Timeout path raises TimeoutError cleanly.
            missing_stage = os.path.join(guest_dir, ".never-created")
            with mock.patch.object(metal, "TokenizerProcess", return_value=mock.MagicMock()):
                with self.assertRaises(TimeoutError):
                    metal.MetalAdapter(
                        guest_dir,
                        "unused-tokenizer",
                        context=metal.DEFAULT_CONTEXT,
                        model=model_path,
                        wait_for_stage_file=missing_stage,
                        stage_wait_timeout=0.05,
                    )
        finally:
            os.unlink(model_path)
            shutil.rmtree(guest_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
