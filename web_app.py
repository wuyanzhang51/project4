# -*- coding: utf-8 -*-
"""Project 4 Web App: NumPy CLIP 图文检索（本地网页版）

启动：python web_app.py            （默认 http://127.0.0.1:8765）
可选：python web_app.py --port 9000 --open

只用 Python 标准库 + 项目已有的 numpy / Pillow，不需要安装 Flask。
图库来自 demo_data/cases.json（10 张图片 + 10 条英文 caption）。
"""
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import argparse
import base64
import json
import mimetypes
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from clip import CLIP

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / 'web'
DEMO_DIR = ROOT / 'demo_data'
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 与页面提示一致：最大 8 MB


class Gallery:
    """加载模型并预计算图库特征，提供两种检索。"""

    def __init__(self):
        started = time.time()
        print('正在加载模型权重 openclip.npz ……', flush=True)
        self.model = CLIP()

        with (DEMO_DIR / 'cases.json').open(encoding='utf-8') as f:
            self.rows = json.load(f)['gallery']

        print(f'正在计算图库特征（{len(self.rows)} 张图片 + {len(self.rows)} 条 caption）……', flush=True)
        # 图库特征只算一次，后续每次查询只编码查询本身
        self.images = np.concatenate(
            [self.model.encode_image(DEMO_DIR / row['image']) for row in self.rows]
        )
        self.texts = self.model.encode_text([row['text'] for row in self.rows])

        self.image_files = {Path(row['image']).name for row in self.rows}
        print(f'就绪，用时 {time.time() - started:.1f} 秒', flush=True)

    def text_search(self, text, top_k):
        """文字搜图：查询文字编码后与图库图片特征比相似度。"""
        query = self.model.encode_text(text)
        scores = self.model.similarity(self.images, query)[:, 0]
        return self._pack(scores, top_k)

    def image_search(self, image_path, top_k):
        """图搜文：上传图片编码后与图库 caption 特征比相似度。"""
        query = self.model.encode_image(image_path)
        scores = self.model.similarity(query, self.texts)[0]
        return self._pack(scores, top_k)

    def _pack(self, scores, top_k):
        results = []
        for rank, index in enumerate(self.model.rank(scores)[:top_k], 1):
            row = self.rows[int(index)]
            results.append({
                'rank': rank,
                'score': round(float(scores[index]), 4),
                'caption': row['caption'],
                'headline': row['headline'],
                'topic': row['topic'],
                'url': row['url'],
                'article_id': row['article_id'],
                'image': '/images/' + Path(row['image']).name,
            })
        return results

    def stats(self):
        return {
            'gallery_images': len(self.rows),
            'gallery_captions': len(self.rows),
        }


GALLERY = None


class Handler(BaseHTTPRequestHandler):
    server_version = 'NumPyCLIPWeb/1.0'
    protocol_version = 'HTTP/1.1'

    # ---------- 基础工具 ----------
    def _send(self, status, body, content_type):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status, payload):
        self._send(status, json.dumps(payload, ensure_ascii=False), 'application/json; charset=utf-8')

    def _read_json(self):
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_UPLOAD_BYTES * 2:
            raise ValueError('请求体为空或过大')
        raw = self.rfile.read(length)
        return json.loads(raw.decode('utf-8'))

    # ---------- GET ----------
    def do_GET(self):
        path = urlparse(self.path).path
        if path in ('/', '/index.html'):
            return self._send_file(WEB_DIR / 'index.html', 'text/html; charset=utf-8')
        if path == '/style.css':
            return self._send_file(WEB_DIR / 'style.css', 'text/css; charset=utf-8')
        if path == '/app.js':
            return self._send_file(WEB_DIR / 'app.js', 'application/javascript; charset=utf-8')
        if path.startswith('/images/'):
            name = path[len('/images/'):]
            if name in GALLERY.image_files:
                return self._send_file(DEMO_DIR / 'images' / name,
                                       mimetypes.guess_type(name)[0] or 'image/jpeg')
            return self._json(404, {'error': '图片不存在'})
        if path == '/api/status':
            return self._json(200, {
                'ok': True,
                'model': 'OpenCLIP ViT-B/32',
                'device': 'NumPy · CPU',
                **GALLERY.stats(),
            })
        return self._json(404, {'error': 'Not found'})

    def _send_file(self, path, content_type):
        try:
            data = Path(path).read_bytes()
        except OSError:
            return self._json(404, {'error': '文件不存在'})
        self._send(200, data, content_type)

    # ---------- POST ----------
    def do_POST(self):
        path = urlparse(self.path).path
        if path == '/api/search/text':
            return self._handle_text()
        if path == '/api/search/image':
            return self._handle_image()
        if path == '/api/shutdown':
            self._json(200, {'ok': True})
            print('收到停止请求，服务即将退出。', flush=True)
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        return self._json(404, {'error': 'Not found'})

    def _top_k(self, payload):
        try:
            top_k = int(payload.get('top_k', 5))
        except (TypeError, ValueError):
            top_k = 5
        return max(1, min(top_k, len(GALLERY.rows)))

    def _handle_text(self):
        try:
            payload = self._read_json()
        except Exception as exc:
            return self._json(400, {'error': f'请求格式错误：{exc}'})
        text = (payload.get('text') or '').strip()
        if not text:
            return self._json(400, {'error': '请输入英文描述'})
        top_k = self._top_k(payload)
        try:
            t0 = time.time()
            results = GALLERY.text_search(text, top_k)
            elapsed_ms = int((time.time() - t0) * 1000)
        except Exception as exc:
            return self._json(500, {'error': f'检索失败：{exc}'})
        return self._json(200, {
            'kind': 'text', 'query': text, 'elapsed_ms': elapsed_ms,
            'results': results, **GALLERY.stats(),
        })

    def _handle_image(self):
        try:
            payload = self._read_json()
        except Exception as exc:
            return self._json(400, {'error': f'请求格式错误：{exc}'})
        data_url = payload.get('image') or ''
        filename = payload.get('filename') or 'upload.png'
        top_k = self._top_k(payload)
        if not data_url.startswith('data:image/') or ',' not in data_url:
            return self._json(400, {'error': '请选择 PNG / JPG 等图片文件'})
        try:
            raw = base64.b64decode(data_url.split(',', 1)[1], validate=True)
        except Exception:
            return self._json(400, {'error': '图片数据无法解析'})
        if not raw:
            return self._json(400, {'error': '图片为空'})
        if len(raw) > MAX_UPLOAD_BYTES:
            return self._json(400, {'error': '图片超过 8 MB，请换一张小一点的图片'})

        suffix = Path(filename).suffix.lower() or '.png'
        if suffix not in ('.png', '.jpg', '.jpeg', '.webp', '.bmp'):
            suffix = '.png'
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name
            t0 = time.time()
            results = GALLERY.image_search(tmp_path, top_k)
            elapsed_ms = int((time.time() - t0) * 1000)
        except Exception as exc:
            return self._json(400, {'error': f'无法识别这张图片：{exc}'})
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)  # 查询结束后释放临时文件
                except OSError:
                    pass
        return self._json(200, {
            'kind': 'image', 'query': filename, 'elapsed_ms': elapsed_ms,
            'results': results, **GALLERY.stats(),
        })

    # 精简访问日志
    def log_message(self, fmt, *args):
        if '/api/' in (args[0] if args else ''):
            print('[%s] %s' % (time.strftime('%H:%M:%S'), fmt % args), flush=True)


def main():
    global GALLERY
    parser = argparse.ArgumentParser(description='NumPy CLIP 图文检索 Web App')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open', action='store_true', help='启动后自动打开浏览器')
    args = parser.parse_args()

    GALLERY = Gallery()

    # 默认端口若被系统占用或排除，自动顺延尝试后面的端口
    server = None
    actual_port = args.port
    last_error = None
    for candidate in range(args.port, args.port + 10):
        try:
            server = ThreadingHTTPServer((args.host, candidate), Handler)
            actual_port = candidate
            break
        except OSError as exc:
            last_error = exc
    if server is None:
        print(f'无法监听 {args.host}:{args.port}–{args.port + 9}：{last_error}', flush=True)
        raise SystemExit(1)
    if actual_port != args.port:
        print(f'端口 {args.port} 不可用，已改用 {actual_port}。', flush=True)
    server.daemon_threads = True

    url = f'http://{args.host}:{actual_port}'
    print(f'服务已启动：{url}', flush=True)
    print('按 Ctrl+C 或点击页面右上角“停止服务”可结束。', flush=True)
    if args.open:
        threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止服务。', flush=True)
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
