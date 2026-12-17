# -*- coding: utf-8 -*-
"""远程只读访问 EOS 上的 ROOT 文件（HTTP Range），用于超过 R2 下载上限的大文件。

背景（实测）：
  - `https://opendata.cern.ch/record/<id>/files/<key>` 不支持 HTTP Range（发 Range 仍回 200 全量）。
  - `https://eospublic.cern.ch//eos/...`（即 record metadata 里 `files[].uri` 的 root:// 路径换成 https）
    **支持** Range，回 206 + Content-Range。但默认证书链校验失败
    （CERTIFICATE_VERIFY_FAILED: self signed certificate in certificate chain），
    只能关闭校验。这里读的是公开数据，只读、不改，故接受；已如实记录。

字节数由 ByteCounter 统计，写进证据 JSON，用来证明「没有整文件下载」。
"""
from __future__ import annotations

import time

import urllib3
import requests

urllib3.disable_warnings()


def uri_to_https(uri: str) -> str:
    """root://eospublic.cern.ch//eos/... -> https://eospublic.cern.ch//eos/..."""
    if uri.startswith("root://"):
        rest = uri[len("root://"):]
        host, _, path = rest.partition("/")
        return "https://" + host + "/" + path
    return uri


class ByteCounter:
    def __init__(self):
        self.bytes = 0
        self.requests = 0

    def add(self, n, nreq=1):
        self.bytes += n
        self.requests += nreq

    def as_dict(self):
        return {"bytes": self.bytes, "requests": self.requests,
                "mb": round(self.bytes / 1048576.0, 2)}


class RangeFile:
    """文件型对象：read(n) / seek(pos) / tell()，每次读都发一个 Range 请求。"""

    def __init__(self, url: str, counter: ByteCounter | None = None, chunk: int = 8 << 20):
        self.url = url
        self.s = requests.Session()
        self.s.verify = False
        self.counter = counter or ByteCounter()
        self.chunk = chunk
        r = self.s.head(url, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seek(self, pos, whence=0):
        if whence == 0:
            self.pos = int(pos)
        elif whence == 1:
            self.pos = int(self.pos + pos)
        else:
            self.pos = int(self.size + pos)
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        start = self.pos
        stop = min(start + n, self.size) - 1
        last = None
        for attempt in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": "bytes=%d-%d" % (start, stop)},
                               timeout=180)
            except requests.RequestException as exc:  # 连接被对端断开是实测会发生的
                last = exc
                time.sleep(1.5 * (attempt + 1))
                self.s.close()
                self.s = requests.Session()
                self.s.verify = False
                continue
            if r.status_code == 206:
                break
            if r.status_code in (429, 500, 502, 503, 504):
                last = IOError("status %s" % r.status_code)
                time.sleep(1.0 * (attempt + 1))
                continue
            raise IOError("status %s for range %d-%d" % (r.status_code, start, stop))
        else:
            raise IOError("range %d-%d 连续 6 次失败: %r" % (start, stop, last))
        b = r.content
        self.counter.add(len(b))
        self.pos += len(b)
        return b
