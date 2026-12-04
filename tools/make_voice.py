"""Голос для игры: короткие клипы чисел 0–100, знаков действий и фраз (Silero TTS, локально).

    python tools/make_voice.py                # голос baya -> voice/baya/
    python tools/make_voice.py --speaker xenia
    python tools/make_voice.py --pack-only    # только пересобрать voice/<голос>.js из готовых mp3
    python tools/make_voice.py --only good1 over   # перегенерировать отдельные клипы

Что делает:
  1. синтезирует каждую фразу отдельно (модель грузится один раз, ~15 с);
  2. обрезает тишину по краям, выравнивает громкость, мягко гасит концы;
  3. кодирует в mp3 (ffmpeg, моно 32 кГц 64 кбит/с) -> voice/<голос>/<id>.mp3;
  4. пишет voice/<голос>/manifest.json и voice/<голос>.js — все клипы в base64 одним файлом,
     чтобы игра работала и при открытии index.html двойным щелчком, без сервера.

Свой голос (запись диктора, другой TTS): положите mp3 с теми же именами в voice/<папка>/
и запустите с --pack-only --speaker <папка>. Список имён — в CLIPS ниже и в manifest.json.

Silero v4_ru: лицензия моделей CC BY-NC-SA 4.0 — только некоммерческое использование.
Нужны torch, numpy и ffmpeg; модель скачивается с GitHub при первом запуске (или берётся из кэша torch hub).
Ударения проставлены вручную знаком «+» перед ударной гласной.
"""
import argparse
import base64
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SILERO_REPO = Path.home() / '.cache' / 'torch' / 'hub' / 'snakers4_silero-models_master'
SR = 48000

UNITS = ['н+оль', 'од+ин', 'дв+а', 'тр+и', 'чет+ыре', 'п+ять', 'ш+есть', 'с+емь', 'в+осемь', 'д+евять',
         'д+есять', 'од+иннадцать', 'двен+адцать', 'трин+адцать', 'чет+ырнадцать', 'пятн+адцать',
         'шестн+адцать', 'семн+адцать', 'восемн+адцать', 'девятн+адцать']
TENS = {2: 'дв+адцать', 3: 'тр+идцать', 4: 'с+орок', 5: 'пятьдес+ят', 6: 'шестьдес+ят', 7: 'с+емьдесят',
        8: 'в+осемьдесят', 9: 'девян+осто'}


def number_words(n):
    if n < 20:
        return UNITS[n]
    if n == 100:
        return 'ст+о'
    t, u = divmod(n, 10)
    return TENS[t] + ('' if u == 0 else ' ' + UNITS[u])


CLIPS = {str(n): number_words(n) for n in range(101)}
CLIPS.update({
    'plus': 'пл+юс',
    'minus': 'м+инус',
    'times': 'умн+ожить на',
    'div': 'раздел+ить на',
    'good1': 'Пр+авильно!',
    'good2': 'Молод+ец!',
    'good3': 'Отл+ично!',
    'level': 'Н+овый +уровень!',
    'over': 'Стак+ан п+олон!',
    'again': 'Попр+обуй ещё р+аз.',
})


def plain(text):
    return text.replace('+', '')


def load_model():
    import torch
    if SILERO_REPO.exists():  # уже скачано — без сети
        model, _ = torch.hub.load(str(SILERO_REPO), 'silero_tts', source='local', language='ru', speaker='v4_ru',
                                  trust_repo=True, verbose=False)
    else:
        model, _ = torch.hub.load('snakers4/silero-models', 'silero_tts', language='ru', speaker='v4_ru',
                                  trust_repo=True, verbose=False)
    return model


def tidy(x):
    """Обрезать тишину, выровнять громкость, погасить концы."""
    hop = SR // 100  # окна по 10 мс
    n = len(x) // hop
    rms = np.array([np.sqrt((x[i * hop:(i + 1) * hop] ** 2).mean()) for i in range(n)])
    on = np.where(rms > rms.max() * 10 ** (-42 / 20))[0]  # -42 дБ от пика: тихие «ть», «с» остаются
    a = max(0, on[0] * hop - int(0.02 * SR))
    b = min(len(x), (on[-1] + 1) * hop + int(0.08 * SR))
    y = x[a:b].copy()
    voiced = rms[on[0]:on[-1] + 1]
    loud = np.sqrt((voiced[voiced > voiced.max() * 0.1] ** 2).mean())
    gain = min(10 ** (-18 / 20) / loud, 10 ** (-1 / 20) / np.abs(y).max())  # RMS -18 дБ, пик не выше -1 дБ
    y *= gain
    fi, fo = int(0.005 * SR), int(0.03 * SR)
    y[:fi] *= np.linspace(0, 1, fi)
    y[-fo:] *= np.linspace(1, 0, fo)
    return y


def write_mp3(y, out):
    tmp = out.with_suffix('.wav')
    with wave.open(str(tmp), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(tmp), '-ac', '1', '-ar', '32000',
                    '-b:a', '64k', str(out)], check=True)
    tmp.unlink()
    return len(y) / SR


def pack(vdir, speaker):
    manifest = json.loads((vdir / 'manifest.json').read_text(encoding='utf-8'))
    clips = {}
    for cid, meta in manifest['clips'].items():
        f = vdir / meta['file']
        if f.exists():
            clips[cid] = {'text': meta['text'], 'b64': base64.b64encode(f.read_bytes()).decode('ascii')}
    body = json.dumps({'name': speaker, 'engine': manifest.get('engine', ''), 'clips': clips},
                      ensure_ascii=False, separators=(',', ':'))
    out = vdir.parent / f'{speaker}.js'
    out.write_text('// Сгенерировано tools/make_voice.py — не править руками.\nwindow.RU_VOICE=' + body + ';\n',
                   encoding='utf-8')
    print(f'{out}: {len(clips)} клипов, {out.stat().st_size / 1024:.0f} КБ')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--speaker', default='baya')
    ap.add_argument('--pack-only', action='store_true')
    ap.add_argument('--only', nargs='+', metavar='ID', help='перегенерировать только эти клипы')
    args = ap.parse_args()
    vdir = ROOT / 'voice' / args.speaker
    vdir.mkdir(parents=True, exist_ok=True)
    if not args.pack_only:
        model = load_model()
        mp = vdir / 'manifest.json'
        manifest = json.loads(mp.read_text(encoding='utf-8')) if args.only and mp.exists() else             {'engine': f'Silero v4_ru, голос {args.speaker}', 'clips': {}}
        for cid, text in CLIPS.items():
            if args.only and cid not in args.only:
                continue
            # точка в конце числа даёт законченную интонацию: без неё Silero, бывает, глотает слово («восемнадцать»)
            say = text + '.' if cid.isdigit() else text
            audio = model.apply_tts(text=say, speaker=args.speaker, sample_rate=SR, put_accent=True, put_yo=True)
            dur = write_mp3(tidy(audio.numpy().astype(np.float32)), vdir / f'{cid}.mp3')
            manifest['clips'][cid] = {'file': f'{cid}.mp3', 'text': plain(text), 'duration': round(dur, 2)}
            print(f'{cid:6} {dur:4.2f} с  {plain(text)}', flush=True)
        (vdir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    pack(vdir, args.speaker)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
