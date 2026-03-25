#!/usr/bin/env python3
# benchmark.py - GPT-OSS-120B 推論效能測試（使用內建 timings）

import json
import time
import subprocess
import urllib.request

BASE_URL = "http://localhost:8180"
RESULTS = []

def get_gpu_memory_mb():
    """GB10 統一記憶體，從 Process 欄位加總"""
    try:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            total = 0
            for line in result.stdout.strip().split("\n"):
                if line.strip():
                    parts = line.strip().split(",")
                    if len(parts) == 2:
                        try:
                            total += int(parts[1].strip())
                        except:
                            pass
            return total if total > 0 else None
    except:
        pass
    return None
def chat_request(prompt: str, max_tokens: int = 300):
    """
    非 streaming 請求，直接從 timings 欄位取得精確指標
    GPT-OSS 輸出在 reasoning_content（思考）+ content（最終答案）
    """
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "temperature": 0.1,
    }).encode()

    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"}
    )

    t_wall_start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        raw = resp.read()
    t_wall_end = time.perf_counter()

    data = json.loads(raw)
    timings = data.get("timings", {})
    usage = data.get("usage", {})
    choice = data["choices"][0]["message"]

    # 輸出內容（reasoning_content 或 content）
    output_text = choice.get("reasoning_content") or choice.get("content") or ""

    return {
        "wall_time_s":    round(t_wall_end - t_wall_start, 2),
        "timings":        timings,
        "usage":          usage,
        "output_preview": output_text[:120],
        "output_len":     len(output_text),
    }


def make_prompt(target_tokens: int) -> str:
    """
    用英文產生 prompt，英文約 1 token = 4 chars，估算更準確
    """
    unit = "Please analyze the semantic structure and logical relationships in the following text. "
    # unit ≈ 20 tokens, 85 chars
    repeats = (target_tokens // 20) + 1
    text = unit * repeats
    # 1 token ≈ 4 chars
    return text[:target_tokens * 4]

def print_header(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")

def test_context(label: str, input_tokens: int, max_tokens: int = 300):
    print_header(f"Context = {label}")

    prompt = make_prompt(input_tokens)
    print(f"  Prompt: {len(prompt):,} chars (~{len(prompt)//3:,} tokens)")

    mem_before = get_gpu_memory_mb()

    try:
        result = chat_request(prompt, max_tokens=max_tokens)
    except Exception as e:
        print(f"  ❌ 請求失敗: {e}")
        return

    mem_after = get_gpu_memory_mb()
    t = result["timings"]
    u = result["usage"]

    # ── 從 timings 計算精確指標 ──────────────────────────────
    # prompt_ms   = prefill 花的時間
    # prompt_n    = prefill token 數
    # predicted_ms = decode 花的時間
    # predicted_n  = decode token 數
    prompt_ms    = t.get("prompt_ms",    0)
    prompt_n     = t.get("prompt_n",     u.get("prompt_tokens", 0))
    predicted_ms = t.get("predicted_ms", 0)
    predicted_n  = t.get("predicted_n",  u.get("completion_tokens", 0))

    prefill_tps = (prompt_n    / prompt_ms    * 1000) if prompt_ms    > 0 else 0
    decode_tps  = (predicted_n / predicted_ms * 1000) if predicted_ms > 0 else 0
    ttft_ms     = prompt_ms  # TTFT ≈ prefill 完成時間

    stable = predicted_n > 0

    print(f"  穩定運行:      {'✅ 是' if stable else '❌ 否'}")
    print(f"  TTFT:          {ttft_ms:.0f} ms")
    print(f"  Prefill:       {prompt_n} tokens / {prompt_ms:.0f} ms = {prefill_tps:.0f} t/s")
    print(f"  Decode:        {predicted_n} tokens / {predicted_ms:.0f} ms = {decode_tps:.1f} t/s")
    print(f"  Total tokens:  prompt={u.get('prompt_tokens')}  completion={u.get('completion_tokens')}")
    print(f"  Wall time:     {result['wall_time_s']} s")
    if mem_after:
        print(f"  Peak Memory:   {mem_after:,} MB ({mem_after/1024:.1f} GB)")
    print(f"  輸出預覽: {repr(result['output_preview'][:80])}...")

    RESULTS.append({
        "context":      label,
        "stable":       stable,
        "ttft_ms":      round(ttft_ms),
        "prefill_tps":  round(prefill_tps),
        "decode_tps":   round(decode_tps, 1),
        "prompt_tokens":    u.get("prompt_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "peak_mem_mb":  mem_after,
    })

def main():
    print("\n🚀 GPT-OSS-120B 推論效能測試")
    print(f"   目標: {BASE_URL}")

    try:
        urllib.request.urlopen(f"{BASE_URL}/health", timeout=5)
        print("   服務狀態: ✅ 正常")
    except Exception as e:
        print(f"   服務狀態: ❌ {e}")
        return

    # 格式驗證
    print("\n🔍 格式驗證...")
    try:
        r = chat_request("請用一句話打招呼", max_tokens=50)
        t = r["timings"]
        print(f"   ✅ prompt_ms={t.get('prompt_ms'):.0f}  "
              f"predicted_ms={t.get('predicted_ms'):.0f}")
        print(f"   輸出: {repr(r['output_preview'][:60])}")
    except Exception as e:
        print(f"   ❌ {e}")
        return

    # 正式測試
    test_context("8k",  input_tokens=8_000,  max_tokens=300)
    test_context("32k", input_tokens=32_000, max_tokens=300)
    test_context("64k", input_tokens=64_000, max_tokens=300)

    # 彙總
    if RESULTS:
        print_header("📊 彙總報告")
        header = f"  {'Context':<8} {'穩定':<6} {'TTFT(ms)':<12} {'Prefill(t/s)':<14} {'Decode(t/s)':<12} {'Peak Mem(GB)'}"
        print(header)
        print(f"  {'-'*64}")
        for r in RESULTS:
            mem = f"{r['peak_mem_mb']/1024:.1f}" if r["peak_mem_mb"] else "N/A"
            print(f"  {r['context']:<8} {'✅' if r['stable'] else '❌':<6} "
                  f"{r['ttft_ms']:<12} {r['prefill_tps']:<14} "
                  f"{r['decode_tps']:<12} {mem}")

        with open("benchmark_result.json", "w") as f:
            json.dump(RESULTS, f, indent=2, ensure_ascii=False)
        print("\n  結果已存至 benchmark_result.json")

if __name__ == "__main__":
    main()
