import requests

url = "http://127.0.0.1:8000/chat"
data = {"session_id": "caiwen_session_01", "question": "请问学校的奖学金评定标准和申请流程是怎样的？"}

with requests.post(url, json=data, stream=True) as response:
    for line in response.iter_lines():
        if line:
            print(line.decode("utf-8"))