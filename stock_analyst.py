import os
import sys
import requests
import yfinance as yf
import pandas as pd
import ta

# ==========================================
# 1. 系統環境變數讀取與詳細 Debug
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

WATCH_LIST = ["2330.TW", "2454.TW", "2317.TW"]

def validate_env():
    missing = []
    if not GEMINI_API_KEY: missing.append("GEMINI_API_KEY")
    if not TELEGRAM_BOT_TOKEN: missing.append("TELEGRAM_BOT_TOKEN")
    if not TELEGRAM_CHAT_ID: missing.append("TELEGRAM_CHAT_ID")
    
    if missing:
        print(f"❌ 嚴重錯誤：GitHub Secrets 缺少以下變數: {', '.join(missing)}")
        print("💡 請至 GitHub Settings -> Secrets and variables -> Actions 確認名稱是否完全大寫且無多餘空白。")
        sys.exit(1)

# ==========================================
# 2. 量化特徵提取引擎 (Quant Feature Engine)
# ==========================================
def extract_quant_features(ticker_symbol: str) -> dict:
    try:
        stock = yf.Ticker(ticker_symbol)
        df = stock.history(period="1y")
        
        if df.empty or len(df) < 30:
            print(f"⚠️ [Skip] {ticker_symbol} 數據不足。")
            return None

        # 均線計算
        df['MA5'] = df['Close'].rolling(window=5).mean()
        df['MA20'] = df['Close'].rolling(window=20).mean()
        df['MA60'] = df['Close'].rolling(window=min(len(df), 60)).mean()
        df['MA240'] = df['Close'].rolling(window=min(len(df), 240)).mean()

        # 技術指標
        kd = ta.momentum.StochasticOscillator(high=df['High'], low=df['Low'], close=df['Close'], window=9, smooth_window=3)
        df['K'] = kd.stoch()
        df['D'] = kd.stoch_signal()
        df['RSI'] = ta.momentum.rsi(close=df['Close'], window=14)

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        vol_ma20 = df['Volume'].tail(20).mean()
        volume_ratio = latest['Volume'] / vol_ma20 if vol_ma20 > 0 else 1.0

        info = stock.info
        pe_ratio = info.get('forwardPE') or info.get('trailingPE') or 0.0
        pb_ratio = info.get('priceToBook') or 0.0
        dividend_yield = (info.get('dividendYield') or 0.0) * 100

        # 量化評分 (0-100)
        score = 50
        if latest['Close'] > latest['MA20']: score += 10
        if latest['Close'] > latest['MA60']: score += 10
        if latest['Close'] > latest['MA240']: score += 10
        if latest['K'] > latest['D']: score += 10
        if 30 <= latest['RSI'] <= 65: score += 5
        if volume_ratio > 1.5: score += 5

        stock_name = info.get('shortName') or info.get('longName') or ticker_symbol

        return {
            "symbol": ticker_symbol,
            "name": stock_name,
            "price": round(float(latest['Close']), 2),
            "change_pct": round(float(((latest['Close'] - prev['Close']) / prev['Close']) * 100), 2),
            "ma5": round(float(latest['MA5']), 2),
            "ma20": round(float(latest['MA20']), 2),
            "ma60": round(float(latest['MA60']), 2),
            "ma240": round(float(latest['MA240']), 2),
            "k_value": round(float(latest['K']), 1),
            "d_value": round(float(latest['D']), 1),
            "rsi": round(float(latest['RSI']), 1),
            "volume_ratio": round(float(volume_ratio), 2),
            "pe_ratio": round(float(pe_ratio), 2),
            "pb_ratio": round(float(pb_ratio), 2),
            "dividend_yield": round(float(dividend_yield), 2),
            "quant_score": score
        }
    except Exception as e:
        print(f"❌ 擷取 {ticker_symbol} 失敗: {str(e)}")
        return None

# ==========================================
# 3. Gemini 低溫推理模組 (相容 API 最新版)
# ==========================================
def analyze_with_gemini(data: dict) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
    
    prompt = f"""
你是一位擁有 20 年實戰經驗的頂級量化投資分析師。請依據以下真實數據撰寫簡報，嚴禁憑空想像。

【股票量化數據】
• 標的: {data['symbol']} ({data['name']}) | 收盤價: {data['price']} (當日漲跌: {data['change_pct']}%)
• 量化綜合評分: {data['quant_score']} / 100 分
• 均線系統: MA5={data['ma5']}, MA20={data['ma20']}, MA60={data['ma60']}, MA240(年線)={data['ma240']}
• 技術指標: K={data['k_value']}, D={data['d_value']}, RSI={data['rsi']} | 20日均量比={data['volume_ratio']}倍
• 基本面: 本益比 P/E={data['pe_ratio']}, 股淨比 P/B={data['pb_ratio']}, 殖利率={data['dividend_yield']}%

請輸出結構化繁體中文簡報：
📊 **【{data['symbol']} 深度量化診斷】**
• **客觀評分**：{data['quant_score']} / 100 分
• **趨勢與均線**：(分析多空排列、支撐位與壓力位)
• **指標與量能**：(解讀 KD 金叉/死叉、RSI 狀態與爆量訊號)
• **估值面**：(評價本益比與殖利率吸引力)
💡 **操作策略**：(給出短線與中長線佈局建議與止損觀點)
"""

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 800}
    }
    
    try:
        resp = requests.post(url, json=payload, timeout=30)
        res_json = resp.json()
        if 'candidates' in res_json and len(res_json['candidates']) > 0:
            return res_json['candidates'][0]['content']['parts'][0]['text']
        else:
            print(f"⚠️ Gemini 回傳無效內容: {res_json}")
            return f"⚠️ {data['symbol']} AI 診斷生成失敗。"
    except Exception as e:
        print(f"❌ Gemini API 呼叫異常: {str(e)}")
        return f"⚠️ {data['symbol']} API 連線失敗。"

# ==========================================
# 4. Telegram 自動容錯發送模組
# ==========================================
def send_telegram(text: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    
    # 嘗試 1：帶 Markdown 格式
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}
    try:
        res = requests.post(url, json=payload, timeout=15)
        if not res.ok:
            # 嘗試 2：若 Markdown 語法錯位，降級為純文字發送
            print(f"⚠️ Telegram Markdown 發送失敗 ({res.text})，切換為純文字降級重試...")
            payload.pop("parse_mode", None)
            res_retry = requests.post(url, json=payload, timeout=15)
            if res_retry.ok:
                print("✅ Telegram 純文字訊息發送成功！")
            else:
                print(f"❌ Telegram 發送失敗: {res_retry.text}")
        else:
            print("✅ Telegram 訊息發送成功！")
    except Exception as e:
        print(f"❌ 發送 Telegram 訊息異常: {str(e)}")

# ==========================================
# 5. 主程式入口
# ==========================================
if __name__ == "__main__":
    validate_env()
    print("🚀 開始執行量化股票診斷與 AI 推理...")
    
    header = "📈 **【0元 AI 股票量化診斷晨報】**\n\n"
    reports = []
    
    for symbol in WATCH_LIST:
        print(f"🔍 正在處理: {symbol} ...")
        q_data = extract_quant_features(symbol)
        if q_data:
            reports.append(analyze_with_gemini(q_data))
    
    if reports:
        full_content = header + "\n\n---\n\n".join(reports)
        send_telegram(full_content)
        print("🎉 診斷完成，所有程序已執行結束！")
    else:
        print("⚠️ 未能取得任何有效的量化數據。")
