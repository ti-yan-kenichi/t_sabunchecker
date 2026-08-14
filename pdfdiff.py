#!/usr/bin/env python3
"""
pdfdiff.py — 2つのPDFの差分をビジュアルに確認するツール

2つのPDFをページ単位で見比べ、自己完結型のHTMLレポートを生成します。
レポートは以下の5つの見方をボタンで切り替えられます。

  1. 重ね合わせ   : 旧PDF=赤 / 新PDF=青 で重ねる。一致部分は黒、差分だけが赤/青に発色。
  2. 差分ハイライト: 変わったピクセルだけを発色させ、変更箇所を一目で把握。
  3. スワイプ比較 : スライダーで境界を動かし、左右で旧/新を比較。
  4. オニオンスキン: 透明度スライダーで2枚を重ねて確認。
  5. 並べて表示   : 旧/新を横に並べる。

依存: poppler(pdftoppm), Pillow, numpy

使い方:
  python3 pdfdiff.py OLD.pdf NEW.pdf
  python3 pdfdiff.py OLD.pdf NEW.pdf -o report.html --dpi 150 --open
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def check_poppler() -> None:
    if shutil.which("pdftoppm") is None:
        sys.exit(
            "エラー: pdftoppm が見つかりません。poppler をインストールしてください。\n"
            "  macOS : brew install poppler\n"
            "  Ubuntu: sudo apt-get install poppler-utils"
        )


def render_pdf(pdf_path: Path, dpi: int, workdir: Path, prefix: str) -> list[Image.Image]:
    """PDF を各ページ PNG に変換して Image のリストを返す。"""
    if not pdf_path.is_file():
        sys.exit(f"エラー: ファイルが見つかりません: {pdf_path}")
    out_prefix = workdir / prefix
    try:
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), str(pdf_path), str(out_prefix)],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as e:
        sys.exit(f"エラー: PDF の変換に失敗しました ({pdf_path}):\n{e.stderr.decode(errors='ignore')}")

    pages = sorted(workdir.glob(f"{prefix}-*.png"), key=_page_sort_key)
    if not pages:
        sys.exit(f"エラー: ページ画像が生成されませんでした: {pdf_path}")
    return [Image.open(p).convert("RGB") for p in pages]


def _page_sort_key(p: Path) -> int:
    try:
        return int(p.stem.rsplit("-", 1)[-1])
    except ValueError:
        return 0


def pad_to(img: Image.Image, size: tuple[int, int], bg=(255, 255, 255)) -> Image.Image:
    """左上寄せで指定サイズまで白余白を足す。"""
    if img.size == size:
        return img
    canvas = Image.new("RGB", size, bg)
    canvas.paste(img, (0, 0))
    return canvas


def make_overlay(a: np.ndarray, b: np.ndarray) -> Image.Image:
    """旧=赤 / 新=青 の重ね合わせ画像。一致部分は黒、差分だけ発色。"""
    ga = a.mean(axis=2)          # 0..255 (白=255)
    gb = b.mean(axis=2)
    ink_a = 255.0 - ga           # インク量（濃いほど大）
    ink_b = 255.0 - gb
    r = 255.0 - ink_b
    g = 255.0 - np.maximum(ink_a, ink_b)
    bl = 255.0 - ink_a
    out = np.stack([r, g, bl], axis=2).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out)


def make_diff_heat(a: np.ndarray, b: np.ndarray, threshold: int = 24) -> tuple[Image.Image, float]:
    """変更ピクセルをマゼンタで発色させたヒートマップと、変更率(%)を返す。"""
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    mask = diff > threshold
    # ベースは元画像を薄いグレーに退色
    base = a.mean(axis=2, keepdims=True).repeat(3, axis=2)
    faded = (base * 0.25 + 255 * 0.75).astype(np.uint8)
    out = faded.copy()
    out[mask] = [255, 0, 140]  # マゼンタ
    changed_ratio = 100.0 * mask.mean()
    return Image.fromarray(out), changed_ratio


def img_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_pages(old_imgs, new_imgs, threshold):
    """各ページの比較データを組み立てる。"""
    n = max(len(old_imgs), len(new_imgs))
    pages = []
    for i in range(n):
        a_img = old_imgs[i] if i < len(old_imgs) else None
        b_img = new_imgs[i] if i < len(new_imgs) else None

        if a_img is None or b_img is None:
            # 片方にしか無いページ
            present = a_img or b_img
            w, h = present.size
            blank = Image.new("RGB", (w, h), (245, 245, 245))
            a_full = a_img or blank
            b_full = b_img or blank
            pages.append({
                "index": i + 1,
                "old": img_to_data_uri(a_full),
                "new": img_to_data_uri(b_full),
                "overlay": img_to_data_uri(a_full if b_img is None else b_full),
                "diff": img_to_data_uri(present),
                "changed": 100.0,
                "only": "old" if b_img is None else "new",
            })
            continue

        w = max(a_img.width, b_img.width)
        h = max(a_img.height, b_img.height)
        a_full = pad_to(a_img, (w, h))
        b_full = pad_to(b_img, (w, h))
        a = np.asarray(a_full)
        b = np.asarray(b_full)

        overlay = make_overlay(a, b)
        heat, ratio = make_diff_heat(a, b, threshold)

        pages.append({
            "index": i + 1,
            "old": img_to_data_uri(a_full),
            "new": img_to_data_uri(b_full),
            "overlay": img_to_data_uri(overlay),
            "diff": img_to_data_uri(heat),
            "changed": round(ratio, 3),
            "only": None,
        })
    return pages


HTML_TEMPLATE = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PDF差分レポート</title>
<style>
  :root {{ --bg:#0f1115; --panel:#1a1e27; --line:#2c3340; --fg:#e7ebf0; --muted:#9aa4b2; --accent:#4f9cff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Hiragino Kaku Gothic ProN",Meiryo,sans-serif; }}
  header {{ padding:16px 20px; border-bottom:1px solid var(--line); position:sticky; top:0; background:var(--bg); z-index:10; }}
  h1 {{ font-size:16px; margin:0 0 4px; }}
  .files {{ font-size:12px; color:var(--muted); word-break:break-all; }}
  .files b {{ color:var(--fg); font-weight:600; }}
  .swatch {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin:0 4px 0 10px; vertical-align:middle; }}
  .toolbar {{ display:flex; flex-wrap:wrap; gap:8px; padding:12px 20px; border-bottom:1px solid var(--line); align-items:center; position:sticky; top:66px; background:var(--bg); z-index:9; }}
  button.mode {{ background:var(--panel); color:var(--fg); border:1px solid var(--line); padding:7px 12px; border-radius:8px; cursor:pointer; font-size:13px; }}
  button.mode.active {{ background:var(--accent); border-color:var(--accent); color:#fff; }}
  .ctl {{ font-size:12px; color:var(--muted); display:none; align-items:center; gap:8px; }}
  .ctl.show {{ display:flex; }}
  input[type=range] {{ width:180px; }}
  main {{ padding:20px; }}
  .page {{ margin:0 auto 34px; max-width:1100px; }}
  .page-hd {{ display:flex; justify-content:space-between; align-items:baseline; margin-bottom:8px; font-size:13px; color:var(--muted); }}
  .badge {{ font-size:12px; padding:2px 8px; border-radius:10px; background:var(--panel); border:1px solid var(--line); }}
  .badge.diff {{ color:#ff7ac0; border-color:#54314a; }}
  .badge.same {{ color:#63d19e; border-color:#2f5340; }}
  .badge.only {{ color:#ffcf5c; border-color:#5b4c22; }}
  .stage {{ position:relative; background:#fff; border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
  .stage img {{ display:block; width:100%; }}
  .stack {{ position:relative; }}
  .stack img {{ position:absolute; top:0; left:0; }}
  .stack img.base {{ position:relative; }}
  .sbs {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
  .sbs figure {{ margin:0; }}
  .sbs figcaption {{ font-size:12px; color:var(--muted); margin-bottom:6px; text-align:center; }}
  /* swipe */
  .swipe-top {{ clip-path: inset(0 0 0 var(--pos,50%)); }}
  .swipe-line {{ position:absolute; top:0; bottom:0; width:2px; background:var(--accent); left:var(--pos,50%); pointer-events:none; }}
  .hint {{ font-size:12px; color:var(--muted); text-align:center; margin-top:6px; }}
</style>
</head>
<body>
<header>
  <h1>PDF差分レポート</h1>
  <div class="files">
    <span class="swatch" style="background:#e0342f"></span><b>旧:</b> {old_name}<br>
    <span class="swatch" style="background:#2f6fe0"></span><b>新:</b> {new_name}
  </div>
</header>

<div class="toolbar">
  <button class="mode active" data-mode="overlay">重ね合わせ</button>
  <button class="mode" data-mode="diff">差分ハイライト</button>
  <button class="mode" data-mode="swipe">スワイプ比較</button>
  <button class="mode" data-mode="onion">オニオンスキン</button>
  <button class="mode" data-mode="sbs">並べて表示</button>
  <div class="ctl" id="ctl-onion">透明度 <input type="range" min="0" max="100" value="50" id="onion-range"> <span id="onion-val">50%</span></div>
  <div class="ctl" id="ctl-swipe">境界 <input type="range" min="0" max="100" value="50" id="swipe-range"></div>
</div>

<main id="main"></main>

<script>
const PAGES = {pages_json};
const main = document.getElementById('main');
let mode = 'overlay';
let onion = 0.5;
let swipe = 50;

function pageBadge(p) {{
  if (p.only) return `<span class="badge only">${{p.only==='old'?'旧のみ':'新のみ'}}のページ</span>`;
  if (p.changed <= 0.001) return `<span class="badge same">差分なし</span>`;
  return `<span class="badge diff">変更 ${{p.changed}}%</span>`;
}}

function render() {{
  document.querySelectorAll('button.mode').forEach(b=>b.classList.toggle('active', b.dataset.mode===mode));
  document.getElementById('ctl-onion').classList.toggle('show', mode==='onion');
  document.getElementById('ctl-swipe').classList.toggle('show', mode==='swipe');

  main.innerHTML = PAGES.map((p,i)=>{{
    let body = '';
    if (mode==='overlay') {{
      body = `<div class="stage"><img src="${{p.overlay}}"></div>`;
    }} else if (mode==='diff') {{
      body = `<div class="stage"><img src="${{p.diff}}"></div>`;
    }} else if (mode==='sbs') {{
      body = `<div class="sbs">
        <figure><figcaption>旧</figcaption><div class="stage"><img src="${{p.old}}"></div></figure>
        <figure><figcaption>新</figcaption><div class="stage"><img src="${{p.new}}"></div></figure>
      </div>`;
    }} else if (mode==='onion') {{
      body = `<div class="stage stack">
        <img class="base" src="${{p.old}}">
        <img src="${{p.new}}" style="opacity:${{onion}}">
      </div><div class="hint">上=新 / 下=旧（スライダーで新の濃さを調整）</div>`;
    }} else if (mode==='swipe') {{
      body = `<div class="stage stack" data-swipe>
        <img class="base" src="${{p.old}}">
        <img class="swipe-top" src="${{p.new}}" style="--pos:${{swipe}}%">
        <div class="swipe-line" style="--pos:${{swipe}}%"></div>
      </div><div class="hint">左=旧 / 右=新（スライダー、または画像上でドラッグ）</div>`;
    }}
    return `<section class="page">
      <div class="page-hd"><span>ページ ${{p.index}}</span>${{pageBadge(p)}}</div>
      ${{body}}
    </section>`;
  }}).join('');

  if (mode==='swipe') attachSwipeDrag();
}}

function attachSwipeDrag() {{
  document.querySelectorAll('[data-swipe]').forEach(st=>{{
    const move = (e)=>{{
      const rect = st.getBoundingClientRect();
      const x = (e.touches? e.touches[0].clientX : e.clientX) - rect.left;
      const pct = Math.max(0, Math.min(100, x/rect.width*100));
      swipe = pct;
      document.getElementById('swipe-range').value = pct;
      st.querySelector('.swipe-top').style.setProperty('--pos', pct+'%');
      st.querySelector('.swipe-line').style.setProperty('--pos', pct+'%');
    }};
    let down=false;
    st.addEventListener('mousedown', e=>{{down=true; move(e);}});
    window.addEventListener('mouseup', ()=>down=false);
    st.addEventListener('mousemove', e=>{{ if(down) move(e); }});
    st.addEventListener('touchmove', move);
  }});
}}

document.querySelectorAll('button.mode').forEach(b=>{{
  b.addEventListener('click', ()=>{{ mode=b.dataset.mode; render(); }});
}});
document.getElementById('onion-range').addEventListener('input', e=>{{
  onion = e.target.value/100;
  document.getElementById('onion-val').textContent = e.target.value+'%';
  document.querySelectorAll('.stack img:not(.base)').forEach(im=>im.style.opacity=onion);
}});
document.getElementById('swipe-range').addEventListener('input', e=>{{
  swipe = +e.target.value;
  document.querySelectorAll('.swipe-top').forEach(im=>im.style.setProperty('--pos', swipe+'%'));
  document.querySelectorAll('.swipe-line').forEach(l=>l.style.setProperty('--pos', swipe+'%'));
}});

render();
</script>
</body>
</html>
"""


def build_report(old_pdf, new_pdf, out_html, dpi, threshold):
    check_poppler()
    old_pdf = Path(old_pdf)
    new_pdf = Path(new_pdf)
    with tempfile.TemporaryDirectory() as td:
        workdir = Path(td)
        old_imgs = render_pdf(old_pdf, dpi, workdir, "old")
        new_imgs = render_pdf(new_pdf, dpi, workdir, "new")
        pages = build_pages(old_imgs, new_imgs, threshold)

    import json
    html = HTML_TEMPLATE.format(
        old_name=old_pdf.name,
        new_name=new_pdf.name,
        pages_json=json.dumps(pages),
    )
    out_html = Path(out_html)
    out_html.write_text(html, encoding="utf-8")

    total_changed = sum(p["changed"] for p in pages) / max(len(pages), 1)
    return out_html, pages, total_changed


def main():
    ap = argparse.ArgumentParser(
        description="2つのPDFの差分をビジュアルに確認するHTMLレポートを生成します。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("old_pdf", help="比較元(旧)のPDF")
    ap.add_argument("new_pdf", help="比較先(新)のPDF")
    ap.add_argument("-o", "--output", default="pdf_diff_report.html", help="出力HTMLパス (既定: pdf_diff_report.html)")
    ap.add_argument("--dpi", type=int, default=150, help="レンダリング解像度 (既定: 150)")
    ap.add_argument("--threshold", type=int, default=24, help="差分と見なす画素差のしきい値 0-255 (既定: 24)")
    ap.add_argument("--open", action="store_true", help="生成後にブラウザで開く")
    args = ap.parse_args()

    out_html, pages, total = build_report(
        args.old_pdf, args.new_pdf, args.output, args.dpi, args.threshold
    )

    print(f"レポートを生成しました: {out_html}")
    print(f"ページ数: {len(pages)} / 平均変更率: {total:.3f}%")
    for p in pages:
        if p["only"]:
            print(f"  ページ {p['index']}: {'旧' if p['only']=='old' else '新'}のみに存在")
        else:
            print(f"  ページ {p['index']}: 変更 {p['changed']}%")

    if args.open:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.run([opener, str(out_html)], check=False)


if __name__ == "__main__":
    main()
