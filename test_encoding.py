import urllib.request, json

req = urllib.request.Request(
    'http://localhost:5000/predict',
    method='POST',
    headers={'Content-Type': 'application/json'},
    data=b'{"so_phong_ngu":3,"so_tang":4,"dien_tich":60}'
)
resp = urllib.request.urlopen(req)
raw = resp.read()
print("Content-Type:", resp.headers.get("Content-Type"))
print("Raw bytes (first 80):", raw[:80])
text = raw.decode('utf-8')
data = json.loads(text)
print("price_category (Python):", data['price_category'])
print("Is proper Vietnamese?", 'á' in data['price_category'])
