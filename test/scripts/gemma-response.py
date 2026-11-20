import json
import sys
import urllib.request

schema = {'type': 'object', 'properties': {'port': {'type': 'integer'}},
          'required': ['port'], 'additionalProperties': False}
body = {'messages': [{'role': 'user', 'content': 'The service listens on port 8081. Extract the port as JSON.'}],
        'response_format': {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': schema}},
        'temperature': 0, 'max_tokens': 48}
request = urllib.request.Request(sys.argv[1] + '/chat/completions',
                                 json.dumps(body).encode(), {'Content-Type': 'application/json'})
with urllib.request.urlopen(request, timeout=60) as response:
    value = json.loads(json.load(response)['choices'][0]['message']['content'])
if value != {'port': 8081}:
    raise SystemExit(f'Unexpected model response: {value!r}')
