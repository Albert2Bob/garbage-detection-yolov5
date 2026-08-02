# Flask Web demo and REST API

This service loads a local YOLOv5 checkpoint through the repository's PyTorch Hub entry point. It serves a browser UI
at `/` and keeps the JSON object-detection endpoint at `/v1/object-detection/<model>`.

## Start

From the repository root:

```bash
pip install -r requirements-demo.txt
python utils/flask_rest_api/restapi.py \
  --weights runs/train/garbage_yolov5s_clean_server/weights/best.pt \
  --model-name garbage_yolov5s \
  --device 0 \
  --host 0.0.0.0 \
  --port 5000
```

Open `http://127.0.0.1:5000` locally. Binding to `0.0.0.0` exposes the service to the server network, so protect the
port with a firewall or reverse proxy.

## API

```bash
curl -F image=@sample.jpg -F confidence=0.24 \
  http://127.0.0.1:5000/v1/object-detection/garbage_yolov5s
```

The response is a JSON array containing `xmin`, `ymin`, `xmax`, `ymax`, `confidence`, `class`, and `name` for each
detection. Requests accept common image formats up to 16 MB. Set `API_KEY` when starting the service and send it in
the `X-API-Key` header to require authentication.

Official PyTorch Hub models remain available through `--model`, for example `--model yolov5n`, but the garbage demo
should use `--weights` so inference stays tied to the trained project artifact.
