import urllib.parse
import yt_dlp

opts_flat = {"quiet": True, "no_warnings": True, "extract_flat": True, "playlistend": 30}
opts_full = {"quiet": True, "no_warnings": True, "skip_download": True}

queries = [
    ("CHN", "TEDx 中文 演讲"),
    ("CHN", "TEDxTaipei"),
    ("CHN", "一席 演讲"),
    ("JAP", "TEDx 日本語"),
    ("JAP", "TEDxTokyo 日本語"),
    ("JAP", "講演 ビジネス 解説"),
]

for label, q in queries:
    # EgIoAQ%3D%3D = YouTube Subtitles/CC filter
    url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(q)}&sp=EgIoAQ%3D%3D"
    with yt_dlp.YoutubeDL(opts_flat) as ydl:
        res = ydl.extract_info(url, download=False)
        raw_entries = res.get("entries") or []
    cand = [e for e in raw_entries if e and e.get("duration") and 420 <= e["duration"] <= 1500]
    print(f"\n=== {label}: {q} (raw={len(raw_entries)}, 420-1500s={len(cand)}) ===")
    with yt_dlp.YoutubeDL(opts_full) as ydl:
        for e in cand[:5]:
            try:
                info = ydl.extract_info("https://www.youtube.com/watch?v=" + e["id"], download=False)
                subs = [k for k in (info.get("subtitles") or {}).keys() if k.startswith(("zh", "ja"))]
                orig = [k for k in (info.get("automatic_captions") or {}).keys() if k.endswith("-orig")]
                print(
                    f"  {e['id']} | {info.get('duration')}s | lang={info.get('language')} | orig={orig} | manual={subs} | {(info.get('title') or '')[:45]}"
                )
            except Exception as ex:
                print(f"  {e['id']} ERR: {ex}")
