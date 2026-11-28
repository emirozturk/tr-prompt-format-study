#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
format_study.py -- Küçük modellerde Türkçe prompt formatı çalışması (tek dosya).

Eray çalışmasının yöntemi, küçük modellerle ve sadeleştirilmiş tek bir
script olarak:
  * 4 BASE model: Gemma-3-270M, Qwen3-0.6B-Base (M ölçeği); Gemma-3-1B-pt,
              Qwen3-1.7B-Base (B ölçeği). Base modeller hiçbir sohbet şablonuyla
              hizalanmadığı için default ve TR şablonları eşit koşulda, sıfırdan öğrenilir.
  * 5 format: default (aynı ailenin instruct sohbet şablonu) + TR1..TR4. TR işaretleri
              tek token olarak eklenir; her formatta o formatın yapı tokenları LoRA ile
              birlikte eğitilir (CONFIG["tr_marker_mode"]; "text" ile düz metin)
  * 2 veri  : Novus, Yudum (80/10/10, seed 42 -- Eray ile aynı bölme ve test örnekleri)
  * 2 seed  : 42, 1337
  * Ablasyon: Novus, 5.000 ve 20.000 eğitim örneği, bütün formatlar, tek seed (42)
  * Eğitim  : LoRA ayarları Eray ile aynı; süre için efektif batch 16 (LR 5e-5), 3 epoch
  * Ön ölçüm: ince ayar öncesi (zero-shot) bütün formatlar

Metrikler:
  BLEU, chrF, ROUGE-1/2/L (Türkçe uyumlu tokenizer), METEOR, BERTScore-F1
  (xlm-roberta-large, katman 17), Distinct-2, ortalama cevap uzunluğu,
  cevap-PPL (yalnız cevap tokenları), MMLU-TR (harf olasılığı ile),
  doğrulama NLL'i (yalnız cevap metni, bitiş işaretleri hariç -> formatlar arası
  karşılaştırılabilir), isteğe bağlı LLM-as-judge, raporda paired bootstrap + Holm.

Eray çalışmasında görülen sorunlara karşı alınan önlemler:
  * Eğitim metni = üretim istemi + cevap + bitiş işareti. Böylece eğitim ve
    üretim istemi birebir aynıdır (Qwen3 <think> artefaktı oluşmaz).
  * Kayıp yalnız cevap tokenlarında hesaplanır (doğrulama kaybı formatlar
    arasında karşılaştırılabilir).
  * TR işaretleri token olarak eklenir ama embedding/lm_head'in tamamı değil,
    yalnız yapı tokenlarının satırları eğitilir (default'ta şablonun özel
    tokenları, TR'de yeni işaretler); eğitilebilir parametre neredeyse aynıdır.
  * ROUGE, Türkçe karakterleri silmeyen bir tokenizer ile hesaplanır.

KESİNTİYE DAYANIKLI: her koşu kendi klasöründe adım adım ilerler
(adapter -> generations.jsonl -> metrics.json -> mmlu.json). Aynı komut
tekrar çalıştırılınca kaldığı yerden devam eder; eğitim son checkpoint'ten,
üretim son yazılan satırdan sürer.

KULLANIM:
  python format_study.py plan                    # koşu listesi ve durum
  python format_study.py run                     # bekleyen her şey (pre -> main -> ablation)
  python format_study.py run --phase main --model qwen3_0.6b
  python format_study.py report                  # CSV tablolar + anlamlılık testleri
  python format_study.py judge                   # isteğe bağlı LLM-as-judge (gpt-oss-20b, doğrudan yükleme)
  python format_study.py judge --n 20            # hız/çıktı denemesi

Ayarlar aşağıdaki CONFIG sözlüğünde.
"""

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import time
import traceback
from pathlib import Path
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows'ta symlink yok; uyarı zararsız

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data_cache"

# ============================================================================
# AYARLAR
# ============================================================================
CONFIG = {
    # BASE modeller: hiçbir sohbet şablonuyla hizalanmamış. Default ve TR şablonları
    # ince ayarda eşit koşullarda, sıfırdan öğrenilir. "template": default sohbet
    # şablonunun alındığı aynı ailenin instruct sürümü (sözlük aynı; yalnız şablon metni alınır).
    # İki aile x iki boyut: M ölçeği (270M, 0.6B) ve B ölçeği (1B, 1.7B).
    # Eğitim partisi (eff_batch örnek) tek ileri-geri geçişte işlenir; yalnız dolgulu boyu
    # (örnek x en uzun) "train_tokens"ı aşan parti parçalara bölünür (TokenLRTrainer.training_step).
    # Küçük modellerde adım süresini GPU hesabı değil CPU'nun kernel başlatma yükü belirliyor
    # (Gemma 1B: geçiş başına ~15.800 kernel, GPU zamanın ~%10'unda meşgul), bu yük parti
    # boyundan bağımsız. Eski düzen (sabit micro batch 2-4 x birikim) bu yükü adımda 4-8 kez
    # ödüyordu. "train_tokens" en kötü durum ölçülerek seçildi (1400 tokenlık örneklerle):
    # 270M 11.9 GB, 0.6B 11.3, 1B 10.9, 1.7B 14.0 (RTX 4090, 24 GB). Belleği büyük sözlüklerin
    # logit'leri (Gemma 262k, Qwen 151k) ve fp32 kayıp kopyaları dolduruyor. "grad_ckpt":
    # aktivasyonlar yeniden hesaplanır; yalnız 270M'de gerekmiyor (0.6B kapalıyken 2x1400
    # tokende bile 19.7 GB).
    "models": {
        "gemma3_270m": {"hf": "google/gemma-3-270m", "template": "google/gemma-3-270m-it",
                        "train_tokens": 2800, "grad_ckpt": False},
        "qwen3_0.6b": {"hf": "Qwen/Qwen3-0.6B-Base", "template": "Qwen/Qwen3-0.6B",
                       "train_tokens": 5600, "grad_ckpt": True},
        "gemma3_1b": {"hf": "google/gemma-3-1b-pt", "template": "google/gemma-3-1b-it",
                      "train_tokens": 2800, "grad_ckpt": True},
        "qwen3_1.7b": {"hf": "Qwen/Qwen3-1.7B-Base", "template": "Qwen/Qwen3-1.7B",
                       "train_tokens": 5600, "grad_ckpt": True},
    },
    "datasets": {
        "novus": "NovusResearch/turkish_instructions",
        "yudum": "Yudum/turkish-instruct-dataset",
    },
    "formats": ["default", "TR1", "TR2", "TR3", "TR4"],
    "seeds": [42, 1337],
    "ablation_seeds": [42],   # süre için ablasyon tek seed (ana grid iki seed)
    "split_seed": 42,
    "n_val": 500,
    "n_test": 1000,
    "ablation_dataset": "novus",
    "ablation_sizes": [5000, 20000],
    "ablation_formats": ["default", "TR1", "TR2", "TR3", "TR4"],
    "pre_formats": ["default", "TR1", "TR2", "TR3", "TR4"],   # ince ayar öncesi ölçüm
    # None: hiçbir formatta system mesajı yok. Bir metin verilirse yalnız default şablona
    # girer (TR formatlarında system alanı yok) ve karşılaştırma default lehine bozulur.
    "system_prompt": None,
    # Şablon işaretleri:
    # "token" -> TR işaretleri sözlüğe tek token olarak eklenir (yeni satır, işaretin
    #            eski alt-parçalarının ortalamasıyla başlatılır). Adil olsun diye HER
    #            formatta o formatın kendi yapı tokenları LoRA ile birlikte eğitilir:
    #            default'ta şablonun özel tokenları (<|im_start|>, <start_of_turn> ...),
    #            TR'de yeni eklenen işaretler. Embedding'in geri kalanı donuk.
    # "text"  -> TR işaretleri düz metin; hiçbir formatta token satırı eğitilmez.
    # İki mod ayrı klasöre yazılır (results/ ve results_text/), sonuçlar karışmaz.
    # Ön ölçüm (zero-shot) her zaman düz metinle yapılır.
    "tr_marker_mode": "token",
    # --- eğitim ---
    # LoRA ayarları Eray çalışmasıyla aynı. Süre için Eray'dan farklı olanlar: efektif batch
    # 4 -> 16 (LR karekök kuralıyla 2.5e-5 -> 5e-5), epoch 5 -> 3. eval_steps aynı sayı ama
    # adım 4 kat büyük: 4.000 örnekte bir doğrulama (eskiden 1.000).
    "max_len": 2048,
    "lora_r": 8, "lora_alpha": 32, "lora_dropout": 0.1,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "lr": 5e-5, "warmup_ratio": 0.03, "eff_batch": 16,
    "epochs": 3, "eval_steps": 250, "patience": 3, "threshold": 1e-4,
    # yapı tokenı satırlarının LR'si (her formatta aynı). Ortalamadan başlatılan yeni TR
    # işaretleri LoRA LR'si ile neredeyse hiç hareket etmez; default'un tokenları ise ön
    # eğitimden zaten anlamlı gelir. Ayrı ve daha yüksek LR bu dengesizliği giderir.
    "token_lr": 2e-4,
    # --- üretim ---
    # istemler uzunluğa göre sıralanıp toplu üretilir; parti, KV önbelleği için token
    # bütçesiyle sınırlanır (gen_batch x (istem + max_new_tokens) <= gen_token_budget)
    "max_new_tokens": 256, "repetition_penalty": 1.1, "gen_batch": 128, "gen_token_budget": 65536,
    # --- değerlendirme ---
    "eval_batch": 16, "eval_token_budget": 2048,
    "mmlu_batch": 32, "mmlu_token_budget": 8192,
    "bertscore_model": "xlm-roberta-large", "bertscore_layer": 17,
    # ölçeklenmiş BERTScore için baseline: eğitim cevaplarından rastgele (ilgisiz) çift sayısı
    "bertscore_baseline_n": 10000,
    "mmlu_dataset": "malhajar/mmlu_tr-v0.2", "mmlu_n": 500,
    "bootstrap": 10000,
    # --- LLM-as-judge (isteğe bağlı) ---
    # Hakem doğrudan yüklenir (LM Studio gerekmez). Mac'te mlx-lm ile judge_model yolu;
    # yol yoksa judge_model_hf_mlx Hugging Face'ten indirilir. mlx-lm yoksa (ör. CUDA)
    # transformers ile judge_model_hf. gpt-oss akıl yürütme düzeyi: judge_reasoning.
    "judge_model": "~/.lmstudio/models/mlx-community/gpt-oss-20b-MXFP4-Q8",
    "judge_model_hf_mlx": "mlx-community/gpt-oss-20b-MXFP4-Q8",
    "judge_model_hf": "openai/gpt-oss-20b",
    "judge_reasoning": "low", "judge_max_tokens": 1024, "judge_batch": 8,
    "judge_n": 200,
}

# TR formatları: (istem, cevaptan sonra gelen bitiş işareti). Eray Tablo 2 ile aynı.
TR_FORMATS = {
    "TR1": ("[SORU] {i}\n[CEVAP]", ""),
    "TR2": ("<soru>\n{i}\n</soru>\n<cevap>\n", "\n</cevap>"),
    "TR3": ("<|soru|>{i}<|son|>\n<|cevap|>", "<|son|>"),
    "TR4": ("<|baslangic|> <|baslik|><|kullanici|>{i}<|son|><|baslik_sonu|> <|baslik|><|asistan|>",
            "<|son|><|baslik_sonu|> <|bitis|>"),
}
TR_MARKERS = {
    "TR1": ["[SORU]", "[CEVAP]"],
    "TR2": ["<soru>", "</soru>", "<cevap>", "</cevap>"],
    "TR3": ["<|soru|>", "<|cevap|>", "<|son|>"],
    "TR4": ["<|baslangic|>", "<|bitis|>", "<|baslik|>", "<|baslik_sonu|>",
            "<|kullanici|>", "<|asistan|>", "<|son|>"],
}
MARKERS = ["[SORU]", "[CEVAP]", "<soru>", "</soru>", "<cevap>", "</cevap>", "<|soru|>",
           "<|cevap|>", "<|son|>", "<|baslangic|>", "<|bitis|>", "<|baslik|>",
           "<|baslik_sonu|>", "<|kullanici|>", "<|asistan|>"]
THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S)


# ============================================================================
# YARDIMCILAR
# ============================================================================
def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jdump(obj, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)  # atomik yazım


def read_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def repair_jsonl(p):
    """Kesinti yüzünden yarım kalan son satırı atar; sağlam kayıtları döndürür.
    Ekleme (append) ile devam etmeden önce çağrılır, yoksa yeni satır yarım satıra yapışır."""
    p = Path(p)
    if not p.exists():
        return []
    raw = p.read_text(encoding="utf-8")
    good, recs = [], []
    for l in raw.splitlines():
        if not l.strip():
            continue
        try:
            recs.append(json.loads(l))
        except json.JSONDecodeError:
            break
        good.append(l)
    text = "".join(l + "\n" for l in good)
    if text != raw:
        p.write_text(text, encoding="utf-8")
    return recs


def free():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def device_and_dtype():
    import torch
    if torch.cuda.is_available():
        return "cuda", (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


# ============================================================================
# VERİ
# ============================================================================
@lru_cache(maxsize=2)
def load_splits(ds_key):
    """Eray çalışmasıyla aynı: boşlar atılır, input alanı talimata eklenir,
    80/10/10 bölme (seed 42)."""
    from datasets import load_dataset, load_from_disk
    local = DATA / f"instr_{ds_key}"
    if local.exists():
        raw = load_from_disk(str(local))
    else:
        raw = load_dataset(CONFIG["datasets"][ds_key], split="train")
        raw.save_to_disk(str(local))
    cols = raw.column_names
    pick = lambda cands: next((c for c in cands if c in cols), None)
    ik = pick(["instruction", "talimat", "soru", "prompt", "question"])
    xk = pick(["input", "giriş", "giris", "context"])
    ok = pick(["output", "çıktı", "cikti", "response", "answer", "cevap"])

    def _map(ex):
        instr = (ex[ik] or "").strip()
        if xk and ex.get(xk) and str(ex[xk]).strip():
            instr += "\n" + str(ex[xk]).strip()
        return {"instruction": instr, "output": (ex[ok] or "").strip()}

    ds = raw.map(_map, remove_columns=cols)
    ds = ds.filter(lambda e: len(e["instruction"]) > 0 and len(e["output"]) > 0)
    s1 = ds.train_test_split(test_size=0.2, seed=CONFIG["split_seed"])
    s2 = s1["test"].train_test_split(test_size=0.5, seed=CONFIG["split_seed"])
    val = s2["train"].shuffle(seed=CONFIG["split_seed"]).select(range(min(CONFIG["n_val"], len(s2["train"]))))
    test = s2["test"].select(range(min(CONFIG["n_test"], len(s2["test"]))))
    return {"train": s1["train"], "val": val, "test": test}


@lru_cache(maxsize=1)
def load_mmlu():
    from datasets import load_dataset, load_from_disk, concatenate_datasets, get_dataset_config_names
    local = DATA / "mmlu_tr"
    if local.exists():
        ds = load_from_disk(str(local))
    else:
        name = CONFIG["mmlu_dataset"]
        ds = concatenate_datasets([load_dataset(name, s, split="test") for s in get_dataset_config_names(name)])
        ds.save_to_disk(str(local))
    ds = ds.shuffle(seed=42).select(range(min(CONFIG["mmlu_n"], len(ds))))
    items = []
    for ex in ds:
        q = ex.get("question") or ex.get("soru") or ex.get("input")
        ch = ex.get("choices") or ex.get("options") or [ex[k] for k in "ABCD" if k in ex]
        a = ex.get("answer", ex.get("label"))
        if isinstance(a, str) and a.strip().upper() in ("A", "B", "C", "D"):
            a = "ABCD".index(a.strip().upper())
        if q and ch and a is not None and len(ch) == 4:
            items.append({"q": q, "choices": list(ch), "ans": int(a)})
    if len(items) < 0.9 * len(ds):  # sütun adları uyuşmazsa sessizce acc=0 yazılmasın
        raise RuntimeError(f"MMLU-TR: {len(ds)} sorudan yalnız {len(items)} tanesi okunabildi; "
                           f"sütunlar: {ds.column_names}")
    return items


# ============================================================================
# FORMAT: istem / eğitim metni
# ============================================================================
def chat(tok, msgs, add_gen):
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)


def base_msgs(instr):
    sp = CONFIG["system_prompt"]
    return ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": instr}]


class Formatter:
    """Bir model-format çifti için istem ve eğitim metnini kurar.
    Eğitim metni her zaman: istem + cevap + bitiş. Üretimde aynı istem kullanılır."""

    def __init__(self, tok, fmt):
        self.tok, self.fmt = tok, fmt
        ids = tok("x", add_special_tokens=True)["input_ids"]
        self.bos = tok.bos_token if (tok.bos_token and ids and ids[0] == tok.bos_token_id) else ""
        if fmt == "default":
            self.end = self._default_end()
        else:
            self.end = TR_FORMATS[fmt][1] + (tok.eos_token or "")
        # üretimin duracağı tokenlar: modelin eos'u + bu formatın son tokenı
        # (base modelin eos'u ile şablonun tur sonu tokenı farklı olabilir)
        self.stop_ids = {tok.eos_token_id}
        end_ids = tok(self.end, add_special_tokens=False)["input_ids"]
        if end_ids and end_ids[-1] in structure_ids(tok):
            self.stop_ids.add(end_ids[-1])

    def _msgs(self, instr):
        return base_msgs(instr)

    def _default_end(self):
        """Şablonun cevaptan sonra koyduğu tur sonu işaretini bulur
        (Qwen: <|im_end|>, Llama: <|eot_id|>, Gemma: <end_of_turn>)."""
        mark = "CEVAPXQZ"
        full = chat(self.tok, self._msgs("soru") + [{"role": "assistant", "content": mark}], False)
        i = full.find(mark)
        end = full[i + len(mark):].rstrip() if i >= 0 else ""
        return end or (self.tok.eos_token or "")

    def prompt(self, instr):
        if self.fmt == "default":
            return chat(self.tok, self._msgs(instr), True)
        return self.bos + TR_FORMATS[self.fmt][0].format(i=instr)

    def encode(self, instr, answer, with_end=True):
        """(input_ids, labels): istem tokenları maskelenir, kayıp yalnız cevapta."""
        p = self.tok(self.prompt(instr), add_special_tokens=False)["input_ids"]
        a = self.tok(answer + (self.end if with_end else ""), add_special_tokens=False)["input_ids"]
        ids = (p + a)[:CONFIG["max_len"]]
        labels = ([-100] * len(p) + a)[:CONFIG["max_len"]]
        return ids, labels


def structure_ids(tok):
    """Sözlükteki özel/eklenmiş tokenlar (şablon işaretleri bunlardan oluşur)."""
    return set(tok.all_special_ids) | set(getattr(tok, "added_tokens_decoder", {}).keys())


def default_marker_ids(tok):
    """Default sohbet şablonunun kullandığı yapı tokenları (bos/pad hariç)."""
    msgs = base_msgs("soru") + [{"role": "assistant", "content": "cevap"}]
    ids = tok(chat(tok, msgs, False), add_special_tokens=False)["input_ids"]
    special = structure_ids(tok) - {tok.bos_token_id, tok.pad_token_id}
    return sorted({i for i in ids if i in special})


def clean(text):
    text = THINK_RE.sub("", text)
    cut = len(text)
    for m in MARKERS:
        i = text.find(m)
        if i != -1:
            cut = min(cut, i)
    return text[:cut].strip()


# ============================================================================
# MODEL
# ============================================================================
def uses_tokens(fmt):
    return fmt != "default" and CONFIG["tr_marker_mode"] == "token"


def load_tokenizer(model_key):
    from transformers import AutoTokenizer
    spec = CONFIG["models"][model_key]
    tok = AutoTokenizer.from_pretrained(spec["hf"])
    if spec.get("template") and spec["template"] != spec["hf"]:
        tok.chat_template = AutoTokenizer.from_pretrained(spec["template"]).chat_template
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def add_marker_tokens(model, tok, fmt):
    """TR işaretlerini sözlüğe tek token olarak ekler. Yeni embedding satırı,
    işaretin eski alt-parçalarının embedding ortalamasıyla başlatılır (ör.
    [SORU] -> '[', 'S', 'OR', 'U', ']' ortalaması). Böylece token sıfırdan değil,
    modelin zaten bildiği parçaların anlamından başlar. Sabit (deterministik)
    olduğu için eğitimde ve değerlendirmede aynı sonucu verir."""
    import torch
    marks = [m for m in TR_MARKERS[fmt] if len(tok(m, add_special_tokens=False)["input_ids"]) > 1]
    if not marks:
        return []
    pieces = {m: tok(m, add_special_tokens=False)["input_ids"] for m in marks}
    tok.add_tokens(marks)                     # özel değil: çözümlemede metin olarak kalır
    ids = tok.convert_tokens_to_ids(marks)
    emb = model.get_input_embeddings()
    if max(ids) >= emb.weight.shape[0]:      # bazı modellerde boş yedek satır zaten var
        model.resize_token_embeddings(max(ids) + 1, mean_resizing=False)
        emb = model.get_input_embeddings()
    out = model.get_output_embeddings()
    with torch.no_grad():
        for m, i in zip(marks, ids):
            emb.weight[i] = emb.weight[pieces[m]].mean(0)
        if out is not None and out.weight.data_ptr() != emb.weight.data_ptr():  # bağsız çıktı katmanı
            for m, i in zip(marks, ids):
                out.weight[i] = out.weight[pieces[m]].mean(0)
    return ids


def load_model(model_key, fmt="default", adapter=None, train=False, seed=42):
    import torch
    from transformers import AutoModelForCausalLM
    dev, dtype = device_and_dtype()
    hf = CONFIG["models"][model_key]["hf"]
    tok = load_tokenizer(model_key)
    # sdpa: Gemma 3'te logit softcapping yok, eager'a gerek yok (eager daha yavaş ve bellek yoğun)
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=dtype, attn_implementation="sdpa").to(dev)
    new_ids = add_marker_tokens(model, tok, fmt) if (uses_tokens(fmt) and (train or adapter)) else []
    # eğitilecek yapı tokenı satırları: TR'de yeni işaretler, default'ta şablonun özel tokenları
    if CONFIG["tr_marker_mode"] != "token":
        train_rows = []
    else:
        train_rows = new_ids if fmt != "default" else default_marker_ids(tok)
    if train:
        # Teacher forcing needs no KV cache; generation reloads the base config.
        model.config.use_cache = False
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(seed)
        model = get_peft_model(model, LoraConfig(
            r=CONFIG["lora_r"], lora_alpha=CONFIG["lora_alpha"], lora_dropout=CONFIG["lora_dropout"],
            target_modules=CONFIG["target_modules"], bias="none", task_type="CAUSAL_LM",
            # yalnız formatın yapı tokenı satırları eğitilir (peft >= 0.15)
            trainable_token_indices=train_rows or None))
        model.format_token_rows = train_rows
    elif adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    if not train:
        model.eval()
    return model, tok


# ============================================================================
# EĞİTİM
# ============================================================================
class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        lab = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        att = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab),
                "attention_mask": torch.tensor(att)}


def check_token_rows(model, tok, rows):
    """Eğitilen yapı tokenı satırlarının çıktı katmanına (lm_head) da yansıdığını doğrular.
    Dört modelde de embedding ile lm_head bağlı (tied). peft bu bağı izlemezse işaretin
    yalnız giriş satırı eğitilir, çıktı satırı ortalamada kalır ve model işareti üretmeyi
    (ör. <|son|> ile durmayı) zor öğrenir. Test: satır dışı bir token girilir, delta'lar
    oynatılır; satırların logit'i değişmiyorsa çıktı tarafı eğitilmiyor demektir."""
    import torch
    deltas = [p for n, p in model.named_parameters() if "trainable_tokens_delta" in n]
    if not rows or not deltas:
        return
    probe = next(i for i in tok("a b c d", add_special_tokens=False)["input_ids"] if i not in rows)
    x = torch.tensor([[probe]], device=model.device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        before = model(input_ids=x).logits[0, -1, rows].float()
        for p in deltas:
            p.add_(1.0)
        after = model(input_ids=x).logits[0, -1, rows].float()
        for p in deltas:
            p.sub_(1.0)
    model.train(was_training)
    if torch.allclose(before, after):
        raise RuntimeError("Yapı tokenı satırları lm_head'e yansımıyor (tied embedding peft tarafından "
                           "izlenmiyor). peft'i yükseltin: pip install -U peft")


def make_trainer_cls(train_tokens):
    from transformers import Trainer

    class TokenLRTrainer(Trainer):
        """Yapı tokenı satırlarına (trainable_tokens_delta) CONFIG['token_lr'], geri kalan
        LoRA parametrelerine CONFIG['lr'] uygulanır. Scheduler her grubu kendi LR'si ile ölçekler.
        Bellek bütçesini (train_tokens) aşan parti parçalara bölünür; her parçanın kaybı bütün
        partinin etiket sayısına bölündüğü için gradyan, partinin tek geçişteki gradyanıyla aynı."""

        def training_step(self, model, inputs, num_items_in_batch=None):
            n, T = inputs["input_ids"].shape
            per = max(1, train_tokens // T)
            if per >= n:
                return super().training_step(model, inputs, num_items_in_batch)
            if num_items_in_batch is None:
                num_items_in_batch = inputs["labels"].ne(-100).sum()
            # Transfer the batch once; preserve the existing microbatch order/shapes.
            inputs = self._prepare_inputs(inputs)
            loss = 0
            for s in range(0, n, per):
                part = {k: v[s:s + per] for k, v in inputs.items()}
                loss = loss + super().training_step(model, part, num_items_in_batch)
            return loss

        def create_optimizer(self, *args, **kwargs):
            import torch
            if self.optimizer is None:
                tok_p, rest = [], []
                for n, p in self.model.named_parameters():
                    if p.requires_grad:
                        (tok_p if "trainable_tokens_delta" in n else rest).append(p)
                groups = [{"params": rest, "lr": self.args.learning_rate}]
                if tok_p:
                    groups.append({"params": tok_p, "lr": CONFIG["token_lr"]})
                self.optimizer = torch.optim.AdamW(groups, lr=self.args.learning_rate,
                                                   weight_decay=self.args.weight_decay,
                                                   fused=(self.args.device.type == "cuda"))
            return self.optimizer

    return TokenLRTrainer


def train_run(run, model_key, fmt, ds_key, seed, size):
    import torch
    from transformers import TrainingArguments, EarlyStoppingCallback, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    if (run / "adapter" / "adapter_config.json").exists():
        return
    set_seed(seed)
    t0 = time.time()
    sp = load_splits(ds_key)
    train = sp["train"] if size == "full" else sp["train"].shuffle(seed=seed).select(range(int(size)))
    model, tok = load_model(model_key, fmt=fmt, train=True, seed=seed)
    f = Formatter(tok, fmt)
    check_token_rows(model, tok, model.format_token_rows)

    def enc(ex):
        ids, lab = f.encode(ex["instruction"], ex["output"])
        return {"input_ids": ids, "labels": lab, "length": len(ids)}  # length: uzunluğa göre gruplama

    keep = lambda e: any(l != -100 for l in e["labels"])  # istem max_len'i doldurduysa at
    tr = train.map(enc, remove_columns=train.column_names).filter(keep)
    va = sp["val"].map(enc, remove_columns=sp["val"].column_names).filter(keep)
    dev, dtype = device_and_dtype()
    ckpt = run / "checkpoints"
    spec = CONFIG["models"][model_key]
    B = CONFIG["eff_batch"]
    # warmup adım sayısı elle hesaplanır (transformers 4.x ve 5.x'te aynı çalışsın)
    total = math.ceil(len(tr) / B) * CONFIG["epochs"]
    warmup = int(CONFIG["warmup_ratio"] * total)
    args = TrainingArguments(
        output_dir=str(ckpt), per_device_train_batch_size=B, gradient_accumulation_steps=1,
        per_device_eval_batch_size=max(1, spec["train_tokens"] // 1400),  # en uzun doğrulama örneğine göre
        num_train_epochs=CONFIG["epochs"], learning_rate=CONFIG["lr"], lr_scheduler_type="cosine",
        warmup_steps=warmup, eval_strategy="steps", eval_steps=CONFIG["eval_steps"],
        save_strategy="steps", save_steps=CONFIG["eval_steps"], save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=25, report_to="none", seed=seed, data_seed=seed, remove_unused_columns=False,
        label_names=["labels"],
        # benzer uzunluktaki örnekler aynı partiye: dolgu (padding) hesabı azalır
        train_sampling_strategy="group_by_length", length_column_name="length",
        gradient_checkpointing=spec["grad_ckpt"], gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=(dtype == torch.bfloat16), fp16=(dtype == torch.float16))
    trainer = make_trainer_cls(spec["train_tokens"])(model=model, args=args, train_dataset=tr, eval_dataset=va,
                                 data_collator=Collator(tok.pad_token_id),
                                 callbacks=[EarlyStoppingCallback(CONFIG["patience"], CONFIG["threshold"])])
    last = get_last_checkpoint(str(ckpt)) if ckpt.exists() else None
    if last:
        print(f"    checkpoint'ten devam: {Path(last).name}")
    trainer.train(resume_from_checkpoint=last)
    # formatlar arası karşılaştırma için doğrulama kaybı: yalnız cevap metni, bitiş işaretleri
    # hariç (eval_loss bitiş tokenlarını da içerir; TR4'te ~5, default'ta 1 kolay token)
    model.eval()
    val_nll = answer_nll(model, tok, f, [dict(e) for e in sp["val"]])
    model.save_pretrained(str(run / "adapter"))
    tok.save_pretrained(str(run / "adapter"))
    evals = [(h["step"], h["eval_loss"]) for h in trainer.state.log_history if "eval_loss" in h]
    jdump({
        "model": model_key, "format": fmt, "dataset": ds_key, "seed": seed, "train_size": size,
        "n_train": len(tr), "n_val": len(va),
        "marker_mode": CONFIG["tr_marker_mode"],
        "base_model": CONFIG["models"][model_key]["hf"],
        "best_val_loss": trainer.state.best_metric, "val_nll_answer": round(val_nll, 5),
        "eval_losses": evals,
        "lr": CONFIG["lr"], "token_lr": CONFIG["token_lr"], "system_prompt": CONFIG["system_prompt"],
        "eff_batch": B, "train_tokens": spec["train_tokens"], "grad_ckpt": spec["grad_ckpt"],
        "epochs": CONFIG["epochs"],
        "global_steps": trainer.state.global_step, "epochs_done": trainer.state.epoch,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_time_s": round(time.time() - t0, 1),
        "log_history": trainer.state.log_history,
    }, run / "train_log.json")
    shutil.rmtree(ckpt, ignore_errors=True)  # adaptör kaydedildi, checkpoint'ler gereksiz
    del trainer, model
    free()


# ============================================================================
# DEĞERLENDİRME
# ============================================================================
def generate(model, tok, f, examples, out_path):
    """Açgözlü, sol dolgulu toplu üretim. İstemler uzundan kısaya sıralanır (benzer uzunluklar
    aynı partide, dolgu az); parti boyu token bütçesiyle sınırlanır. Kayıtlar üretildikçe
    eklenir, devam ederken "i" alanına bakılır; bitince dosya "i" sırasına göre yeniden yazılır
    (per_example ve anlamlılık testleri örnekleri sıra ile eşleştirir)."""
    import torch
    recs = repair_jsonl(out_path)
    done = {r["i"] for r in recs}
    todo = [i for i in range(len(examples)) if i not in done]
    if todo:
        tok.padding_side = "left"
        max_in = CONFIG["max_len"] - CONFIG["max_new_tokens"]
        prompts = {i: f.prompt(examples[i]["instruction"]) for i in todo}
        plen = {i: min(len(tok(prompts[i], add_special_tokens=False)["input_ids"]), max_in) for i in todo}
        todo.sort(key=lambda i: -plen[i])
        n0, k = len(done), 0
        with open(out_path, "a", encoding="utf-8") as fh:
            while k < len(todo):
                # en uzun istem partinin başında: bütçe ona göre
                B = max(1, min(CONFIG["gen_batch"],
                               CONFIG["gen_token_budget"] // (plen[todo[k]] + CONFIG["max_new_tokens"])))
                chunk = todo[k:k + B]
                enc = tok([prompts[i] for i in chunk], return_tensors="pt", padding=True,
                          add_special_tokens=False, truncation=True, max_length=max_in).to(model.device)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=CONFIG["max_new_tokens"], do_sample=False,
                                         repetition_penalty=CONFIG["repetition_penalty"],
                                         pad_token_id=tok.pad_token_id, eos_token_id=sorted(f.stop_ids))
                for j, i in enumerate(chunk):
                    e = examples[i]
                    text = tok.decode(out[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    fh.write(json.dumps({"i": i, "instruction": e["instruction"], "reference": e["output"],
                                         "generation": clean(text)}, ensure_ascii=False) + "\n")
                fh.flush()
                k += len(chunk)
                print(f"      üretim {n0 + k}/{len(examples)}")
        recs = read_jsonl(out_path)
    recs.sort(key=lambda r: r["i"])
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    if Path(out_path).read_text(encoding="utf-8") != text:
        tmp = Path(str(out_path) + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out_path)


def answer_nll(model, tok, f, examples):
    """Batched teacher forcing; preserve per-example loss and original weighting."""
    import torch
    import torch.nn.functional as F
    encoded = []
    for i, e in enumerate(examples):
        ids, lab = f.encode(e["instruction"], e["output"], with_end=False)
        k = sum(l != -100 for l in lab)
        if k:
            encoded.append((i, ids, lab, k))
    encoded.sort(key=lambda x: -len(x[1]))
    losses = {}
    pos = 0
    batch_cap = CONFIG["eval_batch"]
    with torch.no_grad():
        while pos < len(encoded):
            length = len(encoded[pos][1])
            size = max(1, min(batch_cap, CONFIG["eval_token_budget"] // length))
            chunk = encoded[pos:pos + size]
            batch = Collator(tok.pad_token_id)([{"input_ids": ids, "labels": lab}
                                                for _, ids, lab, _ in chunk])
            batch = {k: v.to(model.device) for k, v in batch.items()}
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                           use_cache=False).logits
            values = []
            for row, (_, ids, lab, _) in enumerate(chunk):
                # Each mean uses exactly that example's unmasked shifted labels.
                # Do not average batch means: examples have different answer lengths.
                values.append(F.cross_entropy(logits[row, :len(ids)-1].float(),
                                              batch["labels"][row, 1:len(ids)]))
            for record, value in zip(chunk, torch.stack(values).cpu().tolist()):
                losses[record[0]] = (value, record[3])
            del logits, batch, values
            pos += len(chunk)
    nll, n = 0.0, 0
    for i in sorted(losses):
        value, k = losses[i]
        nll += value * k
        n += k
    return nll / max(n, 1)


class TrTokenizer:
    """ROUGE için Türkçe uyumlu tokenizer (rouge_score'un varsayılanı ç,ğ,ı,ö,ş,ü'yü siler)."""
    def tokenize(self, text):
        return re.findall(r"\w+", text.replace("I", "ı").replace("İ", "i").lower())


_BERT_SCORERS = {}


def bert_f1(cands, refs):
    """Reuse the scorer in RAM, retaining the original dtype, layer and batch size.
    Park it on CPU between calls so training keeps all available VRAM.
    """
    import torch
    from bert_score import BERTScorer
    import bert_score.utils as bs_utils
    if not getattr(bs_utils.sent_encode, "_empty_fix", False):
        # transformers 5'te build_inputs_with_special_tokens yok; bert_score boş metinde onu çağırıyor.
        # encode("") aynı sonucu verir: [CLS, SEP]
        _orig_sent_encode = bs_utils.sent_encode
        def _sent_encode(tok, sent):
            return tok.encode("", add_special_tokens=True) if not sent.strip() else _orig_sent_encode(tok, sent)
        _sent_encode._empty_fix = True
        bs_utils.sent_encode = _sent_encode
    key = (CONFIG["bertscore_model"], CONFIG["bertscore_layer"])
    if key not in _BERT_SCORERS:
        _BERT_SCORERS.clear()
        _BERT_SCORERS[key] = BERTScorer(model_type=key[0], num_layers=key[1],
                                       batch_size=32, lang="tr", device="cpu")
    scorer = _BERT_SCORERS[key]
    scorer.device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        scorer._model.to(scorer.device)
        return scorer.score(cands, refs, batch_size=32, verbose=False)[2].cpu()
    finally:
        scorer._model.to("cpu")
        scorer.device = "cpu"


def text_metrics(recs):
    import sacrebleu
    from rouge_score import rouge_scorer
    from nltk.translate.meteor_score import meteor_score
    import nltk
    for pkg in ["wordnet", "omw-1.4"]:
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)
    cands = [r["generation"] for r in recs]
    refs = [r["reference"] for r in recs]
    rs = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=TrTokenizer())
    per = {"rouge1": [], "rougeL": [], "meteor": [], "chrf": []}
    r2 = []
    for c, r in zip(cands, refs):
        sc = rs.score(r, c)
        per["rouge1"].append(sc["rouge1"].fmeasure)
        r2.append(sc["rouge2"].fmeasure)
        per["rougeL"].append(sc["rougeL"].fmeasure)
        try:
            per["meteor"].append(meteor_score([r.split()], c.split()))
        except Exception:
            per["meteor"].append(0.0)
        per["chrf"].append(sacrebleu.sentence_chrf(c, [r]).score / 100.0)
    F = bert_f1(cands, refs)
    per["bertscore_f1"] = [float(x) for x in F]
    big, uniq = 0, set()
    for c in cands:
        t = c.split()
        big += max(len(t) - 1, 0)
        uniq.update(zip(t, t[1:]))
    mean = lambda x: round(100.0 * sum(x) / max(len(x), 1), 2)
    m = {"bleu": round(sacrebleu.corpus_bleu(cands, [refs]).score, 3),
         "chrf": round(sacrebleu.corpus_chrf(cands, [refs]).score, 2),
         "rouge1": mean(per["rouge1"]), "rouge2": mean(r2), "rougeL": mean(per["rougeL"]),
         "meteor": mean(per["meteor"]), "bertscore_f1": mean(per["bertscore_f1"]),
         "distinct2": round(100.0 * len(uniq) / max(big, 1), 2),
         "gen_words": round(sum(len(c.split()) for c in cands) / max(len(cands), 1), 1),
         "empty_rate": mean([1.0 if not c.strip() else 0.0 for c in cands]),
         "n": len(recs)}
    return m, per


def bertscore_baseline():
    """Ölçeklenmiş BERTScore için Türkçe baseline (bert_score'da 'tr' yok). bert_score'un
    yöntemi: birbiriyle ilgisiz rastgele cümle çiftlerinin ortalama F1'i. Çiftler iki veri
    setinin EĞİTİM cevaplarından alınır (test sızıntısı yok). Bir kez hesaplanıp saklanır.
    Ölçekleme: (F - b) / (1 - b). b ~ ilgisiz metin düzeyi -> 0; birebir aynı metin -> 1."""
    path = DATA / f"bertscore_baseline_tr_{CONFIG['bertscore_model']}_L{CONFIG['bertscore_layer']}.json"
    if path.exists():
        return jload(path)["f1"]
    texts = [e["output"] for k in CONFIG["datasets"] for e in load_splits(k)["train"]]
    rng = random.Random(42)
    n = CONFIG["bertscore_baseline_n"]
    pairs = [rng.sample(texts, 2) for _ in range(n)]
    print(f"BERTScore baseline hesaplanıyor ({n} rastgele çift, bir kez)...")
    F = bert_f1([a for a, _ in pairs], [b for _, b in pairs])
    b = float(F.mean())
    jdump({"f1": b, "n_pairs": n, "model": CONFIG["bertscore_model"], "layer": CONFIG["bertscore_layer"],
           "source": "Novus + Yudum eğitim cevapları, rastgele ilgisiz çiftler (seed 42)"}, path)
    return b


def mmlu_eval(model, tok, f, out_path):
    """MMLU-TR: soru + seçenekler formatın istemiyle verilir, A/B/C/D harflerinin
    ilk-token olasılığı karşılaştırılır. Yarım kalırsa kaldığı yerden devam eder."""
    import torch
    if out_path.exists():
        return jload(out_path)
    items = load_mmlu()
    part = out_path.with_suffix(".partial.jsonl")
    done = len(repair_jsonl(part))
    letter_ids = []
    for L in "ABCD":
        ids = {tok(L, add_special_tokens=False)["input_ids"][0], tok(" " + L, add_special_tokens=False)["input_ids"][0]}
        letter_ids.append(sorted(ids))
    flat_ids = [t for ts in letter_ids for t in ts]
    prompts = []
    for it in items[done:]:
        body = (it["q"].strip() + "\n" + "\n".join(f"{L}) {c}" for L, c in zip("ABCD", it["choices"]))
                + "\nYalnızca doğru seçeneğin harfini yazınız (A, B, C veya D).")
        prompts.append(tok(f.prompt(body), add_special_tokens=False)["input_ids"])
    pos = 0
    with open(part, "a", encoding="utf-8") as fh, torch.no_grad():
        while pos < len(prompts):
            size, longest = 0, 0
            for ids in prompts[pos:pos + CONFIG["mmlu_batch"]]:
                candidate = max(longest, len(ids))
                if size and (size + 1) * candidate > CONFIG["mmlu_token_budget"]:
                    break
                size, longest = size + 1, candidate
            chunk = prompts[pos:pos + size]
            ids = torch.tensor([[tok.pad_token_id] * (longest - len(x)) + x for x in chunk],
                               device=model.device)
            mask = torch.tensor([[0] * (longest - len(x)) + [1] * len(x) for x in chunk],
                                device=model.device)
            positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
            logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                           logits_to_keep=1, use_cache=False).logits[:, -1]
            values = logits[:, flat_ids].float().cpu().tolist()
            for row, v in enumerate(values):
                scores, offset = [], 0
                for ts in letter_ids:
                    scores.append(max(v[offset:offset + len(ts)]))
                    offset += len(ts)
                i = done + pos + row
                fh.write(json.dumps({"i": i, "ans": items[i]["ans"],
                                     "pred": int(max(range(4), key=scores.__getitem__))}) + "\n")
            fh.flush()
            pos += size
            print(f"      MMLU {done + pos}/{len(items)}")
    recs = read_jsonl(part)
    res = {"acc": round(100.0 * sum(r["pred"] == r["ans"] for r in recs) / max(len(recs), 1), 2),
           "n": len(recs)}
    jdump(res, out_path)
    return res


def evaluate(run, model, tok, fmt, ds_key, do_mmlu=True):
    f = Formatter(tok, fmt)
    test = [dict(e) for e in load_splits(ds_key)["test"]]
    gp = run / "generations.jsonl"
    if not (run / "metrics.json").exists():
        generate(model, tok, f, test, gp)
        print("      metrikler hesaplanıyor")
        m, per = text_metrics(read_jsonl(gp))
        m["ppl_answer"] = round(math.exp(answer_nll(model, tok, f, test)), 3)
        jdump(per, run / "per_example.json")
        jdump(m, run / "metrics.json")
    if do_mmlu:
        mmlu_eval(model, tok, f, run / "mmlu.json")


# ============================================================================
# KOŞU PLANI
# ============================================================================
def run_dir(phase, model, ds, fmt, seed=None, size=None):
    name = f"{phase}__{model}__{ds}__{fmt}"
    if phase != "pre":
        name += f"__s{seed}__n{size}"
    return OUT / name


def plan(phase="all", model=None):
    C = CONFIG
    ms = [m for m in C["models"] if model in (None, m)]
    runs = []
    if phase in ("all", "pre"):
        runs += [("pre", m, d, f, None, None) for m in ms for d in C["datasets"] for f in C["pre_formats"]]
    if phase in ("all", "main"):
        runs += [("main", m, d, f, s, "full") for m in ms for f in C["formats"]
                 for d in C["datasets"] for s in C["seeds"]]
    if phase in ("all", "ablation"):
        runs += [("ablation", m, C["ablation_dataset"], f, s, n) for m in ms for f in C["ablation_formats"]
                 for n in C["ablation_sizes"] for s in C["ablation_seeds"]]
    return runs


def is_done(r):
    d = run_dir(*r)
    return (d / "metrics.json").exists() and (d / "mmlu.json").exists()


def cmd_plan(args):
    rs = plan(args.phase, args.model)
    done = 0
    for r in rs:
        d = run_dir(*r)
        st = "DONE" if is_done(r) else ("EĞİTİLDİ" if (d / "adapter").exists() else
                                        ("HATA" if (d / "error.log").exists() else "    "))
        done += st == "DONE"
        print(f"[{st:<8}] {d.name}")
    print(f"\n{done}/{len(rs)} koşu tamamlandı.")


def cmd_run(args):
    rs = [r for r in plan(args.phase, args.model) if not is_done(r)]
    print(f"Bekleyen koşu: {len(rs)}")
    loaded = {}  # pre aşamasında base model bir kez yüklenir
    for k, r in enumerate(rs, 1):
        phase, m, d, fmt, seed, size = r
        rd = run_dir(*r)
        rd.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [{k}/{len(rs)}] {rd.name}")
        try:
            if phase == "pre":
                if loaded.get("key") != m:
                    loaded.clear()
                    free()
                    loaded["key"] = m
                    loaded["model"], loaded["tok"] = load_model(m)
                evaluate(rd, loaded["model"], loaded["tok"], fmt, d)
                continue
            loaded.clear()
            free()
            train_run(rd, m, fmt, d, seed, size)
            model, tok = load_model(m, fmt=fmt, adapter=rd / "adapter")
            evaluate(rd, model, tok, fmt, d)
            del model
        except Exception as e:
            print(f"[HATA] {rd.name}: {type(e).__name__}: {e}")
            with open(rd / "error.log", "a", encoding="utf-8") as fh:
                fh.write(f"{time.ctime()}\n{traceback.format_exc()}\n")
        finally:
            free()
    print("\nBitti. Tablolar için: python format_study.py report")


# ============================================================================
# RAPOR
# ============================================================================
def paired_p(a, b, n_boot, seed=12345):
    import numpy as np
    x = np.asarray(a, float) - np.asarray(b, float)
    if len(x) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    pos = 0.0
    for s in range(0, n_boot, 500):
        mb = x[rng.integers(0, len(x), size=(min(500, n_boot - s), len(x)))].mean(axis=1)
        pos += float((mb > 0).sum()) + 0.5 * float((mb == 0).sum())  # eşitlik yarım sayılır (fark 0 -> p=1)
    frac = pos / n_boot
    return float(x.mean()), min(1.0, max(2 * min(frac, 1 - frac), 1.0 / n_boot))


def holm(ps):
    """Holm-Bonferroni düzeltilmiş p-değerleri (girdi sırasıyla)."""
    order = sorted(range(len(ps)), key=ps.__getitem__)
    adj, run = [1.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def cmd_report(args):
    import pandas as pd
    bs_base = bertscore_baseline()
    rows = []
    for d in sorted(OUT.glob("*__*")):
        if not (d / "metrics.json").exists():
            continue
        p = d.name.split("__")
        row = {"run": d.name, "phase": p[0], "model": p[1], "dataset": p[2],
               "format": p[3],
               "seed": int(p[4][1:]) if len(p) > 4 else None, "train_size": p[5][1:] if len(p) > 5 else None}
        row.update(jload(d / "metrics.json"))
        # boş olmayan cevaplar üzerinden metrikler: "format çöktü" (empty_rate) ile
        # "cevap kötü" ayrı okunabilsin. Boş cevaplar ana metriklerde 0 olarak kalır.
        if (d / "per_example.json").exists():
            per = jload(d / "per_example.json")
            keep = [bool(g["generation"].strip()) for g in read_jsonl(d / "generations.jsonl")]
            # ölçeklenmiş BERTScore yalnız boş olmayanlarda: boş cevabın ham 0'ı ölçekte
            # (0 - b) / (1 - b) ~ -4.8 olur ve ortalamayı anlamsızlaştırır
            per["bertscore_f1_rescaled"] = [(x - bs_base) / (1 - bs_base) for x in per.get("bertscore_f1", [])]
            for k in ("rouge1", "rougeL", "chrf", "bertscore_f1", "bertscore_f1_rescaled"):
                v = [x for x, ok in zip(per.get(k, []), keep) if ok]
                row[k + "_nonempty"] = round(100.0 * sum(v) / len(v), 2) if v else None
        if (d / "mmlu.json").exists():
            row["mmlu_acc"] = jload(d / "mmlu.json")["acc"]
        if (d / "train_log.json").exists():
            t = jload(d / "train_log.json")
            row.update({k: t.get(k) for k in ["best_val_loss", "val_nll_answer", "epochs_done", "global_steps",
                                              "trainable_params", "train_time_s"]})
        if (d / "judge.json").exists():
            row.update({"judge_" + k: v for k, v in jload(d / "judge.json").items()
                        if k in ("correctness", "relevance", "fluency", "faithfulness", "mean", "n")})
        rows.append(row)
    if not rows:
        print("Henüz tamamlanmış koşu yok.")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "all_runs.csv", index=False)
    metrics = [c for c in ["bleu", "chrf", "rouge1", "rouge2", "rougeL", "meteor", "bertscore_f1",
                           "distinct2", "ppl_answer", "mmlu_acc", "val_nll_answer", "best_val_loss", "gen_words",
                           "empty_rate", "rouge1_nonempty", "rougeL_nonempty", "chrf_nonempty",
                           "bertscore_f1_nonempty", "bertscore_f1_rescaled_nonempty",
                           "judge_mean"] if c in df]
    # ana grid: veri seti ve seed ortalaması + seed std (veri seti bazında, ortalaması)
    main = df[df.phase == "main"]
    if len(main):
        mean = main.groupby(["model", "format"])[metrics].mean()
        sstd = main.groupby(["model", "format", "dataset"])[metrics].std().groupby(level=[0, 1]).mean()
        mean.round(3).join(sstd.round(3), rsuffix="_seedstd").to_csv(OUT / "summary_main.csv")
        print(mean[[c for c in ["bleu", "chrf", "rouge1", "bertscore_f1", "distinct2", "mmlu_acc"] if c in mean]]
              .round(2).to_string())
        # anlamlılık: her TR formatı vs default. Her test örneği için önce seed'ler üzerinden
        # ortalama alınır (aynı örnek iki kez sayılmasın), sonra iki veri setinin örnekleri
        # birleştirilir. Bütün testler (model x format x metrik) için Holm düzeltmesi.
        sig = []
        for m in main.model.unique():
            for fmt in [x for x in sorted(main.format.unique()) if x != "default"]:
                for met in ["rouge1", "rougeL", "meteor", "chrf", "bertscore_f1"]:
                    diffs, seed_diffs = [], []
                    for ds in sorted(main.dataset.unique()):
                        sel = lambda f_: main[(main.model == m) & (main.format == f_) & (main.dataset == ds)]
                        ra, rb = sel(fmt), sel("default")
                        seeds = sorted(set(ra.seed) & set(rb.seed))
                        if not seeds:
                            continue
                        pa = [jload(OUT / ra[ra.seed == s].iloc[0].run / "per_example.json")[met] for s in seeds]
                        pb = [jload(OUT / rb[rb.seed == s].iloc[0].run / "per_example.json")[met] for s in seeds]
                        n = min(len(x) for x in pa + pb)
                        diffs += [sum(x[i] for x in pa) / len(seeds) - sum(x[i] for x in pb) / len(seeds)
                                  for i in range(n)]
                        seed_diffs += [round(100 * (sum(x[:n]) - sum(y[:n])) / n, 3) for x, y in zip(pa, pb)]
                    diff, p = paired_p(diffs, [0.0] * len(diffs), CONFIG["bootstrap"])
                    if diff is not None:
                        sig.append({"model": m, "format": fmt, "metric": met, "n_examples": len(diffs),
                                    "diff_vs_default": round(100 * diff, 3),
                                    "diff_per_seed_run": " ".join(map(str, seed_diffs)), "p": round(p, 4)})
        for row, ph in zip(sig, holm([r["p"] for r in sig])):
            row["p_holm"] = round(ph, 4)
        pd.DataFrame(sig).to_csv(OUT / "significance_vs_default.csv", index=False)
    # ablasyon: tam boyut = ana gridin ablasyon veri seti koşuları
    ab = df[df.phase == "ablation"]
    if len(ab):
        full = main[main.dataset == CONFIG["ablation_dataset"]].assign(train_size="full")
        pd.concat([ab, full]).groupby(["model", "format", "train_size"])[metrics].agg(["mean", "std"]) \
            .round(3).to_csv(OUT / "summary_ablation.csv")
    pre = df[df.phase == "pre"]
    if len(pre):
        pre.groupby(["model", "format"])[metrics].mean().round(3).to_csv(OUT / "summary_pre.csv")
    print(f"\nYazıldı: {OUT}/all_runs.csv, summary_main.csv, significance_vs_default.csv, "
          f"summary_ablation.csv, summary_pre.csv")


# ============================================================================
# LLM-AS-JUDGE (isteğe bağlı). Hakem model doğrudan yüklenir: Mac'te mlx-lm,
# değilse (ör. CUDA) transformers. Varsayılan: gpt-oss-20b (OpenAI). Puanlanan modeller
# Gemma ve Qwen ailesinden olduğu için üçüncü bir aileden hakem seçildi.
# ============================================================================
RUBRIC = """You are an impartial Turkish NLP evaluator. Score the CANDIDATE
answer against the REFERENCE for the given INSTRUCTION on four axes from 1 to 5:

  - correctness:  Is the answer factually correct for the instruction?
  - relevance:    Does the answer address what was asked?
  - fluency_tr:   Is the Turkish natural, grammatical, and idiomatic?
  - faithfulness: Is the answer consistent with the reference; no hallucinations?

Return STRICT JSON only, no prose, no code fences:
{"correctness": <1-5>, "relevance": <1-5>, "fluency_tr": <1-5>, "faithfulness": <1-5>}"""
AXES = ["correctness", "relevance", "fluency_tr", "faithfulness"]


def parse_judge(txt):
    """Metindeki son geçerli JSON nesnesini alır (gerekçe metninde süslü parantez olabilir)."""
    for mt in reversed(re.findall(r"\{[^{}]*\}", txt or "", flags=re.S)):
        try:
            d = json.loads(mt)
        except ValueError:
            continue
        if all(isinstance(d.get(k), (int, float)) and 1 <= d[k] <= 5 for k in AXES):
            return {k: float(d[k]) for k in AXES}
    return None


class Judge:
    """Hakem modeli bir kez yükler; toplu (batch) puanlama yapar."""

    def __init__(self, name=None):
        name = name or CONFIG["judge_model"]
        local = Path(os.path.expanduser(name))
        # yerel klasör yoksa: verilen ad bir Hugging Face kimliğiyse onu, değilse varsayılanı kullan
        is_repo = not local.exists() and not name.startswith(("~", "/", ".")) and name.count("/") == 1
        import platform
        import sys
        try:
            import mlx_lm  # noqa: F401  (Apple Silicon)
            self.backend = "mlx"
        except ImportError as e:
            if platform.system() == "Darwin":
                # Mac'te transformers'a düşmek yerine asıl sorunu göster
                raise SystemExit(
                    f"mlx-lm bu Python'da yüklenemedi: {e}\n"
                    f"Kullanılan Python: {sys.executable}\n"
                    f"Kurulum: {sys.executable} -m pip install -U mlx-lm")
            self.backend = "transformers"
        if self.backend == "mlx":
            from mlx_lm import load
            src = str(local) if local.exists() else (name if is_repo else CONFIG["judge_model_hf_mlx"])
            print(f"Hakem yükleniyor (mlx): {src}")
            self.model, self.tok = load(src)
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            src = str(local) if (local.exists() and (local / "model.safetensors.index.json").exists()
                                 and "mlx" not in local.name.lower()) else (name if is_repo else CONFIG["judge_model_hf"])
            print(f"Hakem yükleniyor (transformers): {src}")
            self.tok = AutoTokenizer.from_pretrained(src)
            self.tok.padding_side = "left"
            self.model = AutoModelForCausalLM.from_pretrained(src, dtype="auto", device_map="auto").eval()
            self.torch = torch
        self.name = src

    def _ids(self, ins, ref, cand):
        msgs = [{"role": "system", "content": RUBRIC},
                {"role": "user", "content": f"INSTRUCTION:\n{ins}\n\nREFERENCE:\n{ref}\n\nCANDIDATE:\n{cand}\n"}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            reasoning_effort=CONFIG["judge_reasoning"])
        enc = self.tok.encode(text, add_special_tokens=False) if self.backend == "transformers" \
            else self.tok._tokenizer.encode(text, add_special_tokens=False)
        return list(enc)

    def score(self, items):
        """items: [(talimat, referans, aday)] -> [puan sözlüğü ya da None]"""
        prompts = [self._ids(*it) for it in items]
        n = CONFIG["judge_max_tokens"]
        if self.backend == "mlx":
            texts = None
            try:
                from mlx_lm import batch_generate
                texts = batch_generate(self.model, self.tok, prompts, max_tokens=n).texts
            except (ImportError, TypeError, AttributeError):
                from mlx_lm import generate
                texts = [generate(self.model, self.tok, prompt=p, max_tokens=n) for p in prompts]
        else:
            torch = self.torch
            L = max(len(p) for p in prompts)
            pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
            ids = torch.tensor([[pad] * (L - len(p)) + p for p in prompts], device=self.model.device)
            mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=self.model.device)
            with torch.no_grad():
                out = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=n,
                                          do_sample=False, pad_token_id=pad)
            texts = [self.tok.decode(o[L:], skip_special_tokens=False) for o in out]
        return [parse_judge(t) for t in texts]


def cmd_judge(args):
    if args.n:
        CONFIG["judge_n"] = args.n
    runs = [d for d in sorted(OUT.glob("main__*")) if (d / "generations.jsonl").exists()
            and (args.model is None or d.name.split("__")[1] == args.model)
            and int(d.name.split("__")[4][1:]) in args.seeds]
    print(f"Puanlanacak koşu: {len(runs)} (seed {args.seeds}, {CONFIG['judge_n']} örnek/koşu)")
    judge = None
    for d in runs:
        gens = read_jsonl(d / "generations.jsonl")
        idx = list(range(len(gens)))
        random.Random(42).shuffle(idx)  # aynı veri setindeki bütün koşularda aynı örnekler
        idx = sorted(idx[:CONFIG["judge_n"]])
        part = d / "judge.partial.jsonl"
        done = {r["i"] for r in repair_jsonl(part)}
        todo = [i for i in idx if i not in done]
        if todo and judge is None:
            judge = Judge(args.judge_model)
        t0, B = time.time(), CONFIG["judge_batch"]
        with open(part, "a", encoding="utf-8") as fh:
            for k in range(0, len(todo), B):
                chunk = todo[k:k + B]
                scores = judge.score([(gens[i]["instruction"], gens[i]["reference"], gens[i]["generation"])
                                      for i in chunk])
                for i, sc in zip(chunk, scores):
                    fh.write(json.dumps({"i": i, "scores": sc}) + "\n")
                fh.flush()
                dt = (time.time() - t0) / (k + len(chunk))
                print(f"    {d.name}: {k + len(chunk)}/{len(todo)}  {dt:.1f} s/örnek", flush=True)
        recs = read_jsonl(part)
        valid = [r["scores"] for r in recs if r["scores"]]
        if valid:
            s = {("fluency" if k == "fluency_tr" else k): round(sum(v[k] for v in valid) / len(valid), 3) for k in AXES}
            s["mean"] = round(sum(s.values()) / 4, 3)
            s["n"], s["n_attempted"] = len(valid), len(recs)
            s["judge_model"] = judge.name if judge else CONFIG["judge_model"]
            s["judge_reasoning"] = CONFIG["judge_reasoning"]
            jdump(s, d / "judge.json")
            print(f"  {d.name}: mean={s['mean']} n={s['n']}/{s['n_attempted']}")


# ============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--phase", default="all", choices=["all", "pre", "main", "ablation"])
        p.add_argument("--model", default=None, choices=list(CONFIG["models"]))
    sub.add_parser("report")
    j = sub.add_parser("judge")
    j.add_argument("--model", default=None, choices=list(CONFIG["models"]))
    j.add_argument("--seeds", type=int, nargs="+", default=[42])
    j.add_argument("--judge-model", default=None, help="hakem model yolu ya da Hugging Face kimliği")
    j.add_argument("--n", type=int, default=None, help="koşu başına puanlanacak örnek (varsayılan judge_n)")
    args = ap.parse_args()
    global OUT
    OUT = ROOT / ("results" if CONFIG["tr_marker_mode"] == "token" else "results_text")
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    {"plan": cmd_plan, "run": cmd_run, "report": cmd_report, "judge": cmd_judge}[args.cmd](args)


if __name__ == "__main__":
    main()
