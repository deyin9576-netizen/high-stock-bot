Python
import os
import sys
import json
import requests
import yfinance as yf
import pandas as pd
import ta

# ==========================================
# 1. 配置與環境變數檢查
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# 欲分析的股票代碼列表 (預設：台積電 2330.TW、聯發科 2454.TW、鴻海 2317.TW)
# 可自行增加，台灣股票請務必加上 .TW
WATCH_LIST = ["2330.TW", "2454.TW", "2317.TW"]

if not all([GEMINI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID]):
    print("❌ 錯誤: 缺少必要的環境變數 (Secrets)，請檢查 GitHub Secrets 設定。")
    sys.exit(1)

# ==========================================
# 2. 量化指標抽取引擎 (Quant Feature Engine)
# ==========================================
def extract_quant_features(ticker_symbol: str) -> dict:
    """抓取股票歷史數據，計算技術面與基本面量化指標"""
    try:
        stock = yf.Ticker(ticker_symbol)
        df = stock.history(period="1y")
        
        if df.empty or len(df) < 60:
            print(f"⚠️ {ticker_symbol} 數據不足或代碼錯誤")
            return None

        # 均線計算 (MA)
        df['MA5'] = df['Close'].rolling(window=5).mean()
        df['MA20'] = df['Close'].rolling(window=20).mean()
        df['MA60'] = df['Close'].rolling(window=60).mean()
        df['MA240'] = df['Close'].rolling(window=min(len(df), 240)).mean()

        # 技術指標 (KD, RSI, Bollinger Bands)
        kd = ta.momentum.StochasticOscillator(high=df['High'], low=df['Low'], close=df['Close'], window=9, smooth_window=3)
        df['K'] = kd.stoch()
        df['D'] = kd.stoch_signal()
        df['RSI'] = ta.momentum.rsi(close=df['Close'], window=14)
        
        bollinger = ta.volatility.BollingerBands(close=df['Close'], window=20, window_dev=2)
        df['BB_High'] = bollinger.bollinger_hband()
        df['BB_Low'] = bollinger.bollinger_lband()

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        # 爆量診斷 (當日成交量 vs 20日均量)
        vol_ma20 = df['Volume'].tail(20).mean()
        volume_ratio = latest['Volume'] / vol_ma20 if vol_ma20 > 0 else 1.0

        # 基本面數據
        info = stock.info
        pe_ratio = info.get('forwardPE') or info.get('trailingPE') or 0.0
        pb_ratio = info.get('priceToBook') or 0.0
        dividend_yield = (info.get('dividendYield') or 0.0) * 100

        # 客觀量化評分邏輯 (0-100分)
        score = 50
        if latest['Close'] > latest['MA20']: score += 15
        if latest['Close'] > latest['MA60']: score += 15
        if latest['Close'] > latest['MA240']: score += 10
        if latest['K'] > latest['D']: score += 10 # KD金叉
        if 30 <= latest['RSI'] <= 65: score += 10 # RSI健康區間
        if volume_ratio > 1.5: score += 10 # 帶量攻勢

        features = {
            "symbol": ticker_symbol,
            "name": info.get('shortName', ticker_symbol),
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
        return features
    except Exception as e:
        print(f"❌ 擷取 {ticker_symbol} 數據失敗: {str(e)}")
        return None

# ==========================================
# 3. Gemini AI 決策推理模組
# ==========================================
def analyze_with_gemini(quant_data: dict) -> str:
    """將量化特徵傳給 Gemini 產生專業診斷報告"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
    
    prompt = f"""
你是一位擁有 20 年實戰經驗的頂級量化投資分析師。請依據以下客觀數據進行嚴謹分析，禁止憑空想像。

【股票數據】
- 股票代碼/名稱: {quant_data['symbol']} ({quant_data['name']})
- 最新收盤價: {quant_data['price']} (當日漲跌: {quant_data['change_pct']}%)
- 量化綜合評分: {quant_data['quant_score']} / 100 分
- 均線狀態: 5日線={quant_data['ma5']}, 20日線={quant_data['ma20']}, 60日線={quant_data['ma60']}, 240日年線={quant_data['ma240']}
- 技術指標: K值={quant_data['k_value']}, D值={quant_data['d_value']}, RSI={quant_data['rsi']}
- 成交量能: 20日均量比={quant_data['volume_ratio']} 倍
- 估值面: 本益比 P/E={quant_data['pe_ratio']}, 股淨比 P/B={quant_data['pb_ratio']}, 殖利率={quant_data['dividend_yield']}%

請輸出結構化報告，格式如下：
📊 **【{quant_data['symbol']} 深度量化診斷報告】**
• **客觀評分**：{quant_data['quant_score']} 分
• **趨勢狀態**：(分析多空排列、支撐位與壓力位)
• **指標解讀**：(解讀 KD、RSI 與量能是否爆量或背離)
• **估值與基本面**：(評價本益比與殖利率吸引力)
💡 **操作建議與策略**：(給出短線/中長線的具體應對策略與止損觀點)
"""

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2, # 低創意度，確保嚴謹度
            "maxOutputTokens": 800
        }
    }
    
    try:
        response = requests.post(url, json=payload, timeout=30)
        res_json = response.json()
        analysis = res_json['candidates'][0]['content']['parts'][0]['text']
        return analysis
    except Exception as e:
        print(f"❌ Gemini API 呼叫失敗: {str(e)}")
        return f"⚠️ {quant_data['symbol']} 分析生成失敗。"

# ==========================================
# 4. Telegram 推播模組
# ==========================================
def send_telegram_message(message: str):
    """發送訊息至 Telegram"""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    try:
        requests.post(url, json=payload, timeout=10)
    except Exception as e:
        print(f"❌ Telegram 發送失敗: {str(e)}")

# ==========================================
# 5. 主程式入口
# ==========================================
if __name__ == "__main__":
    print("🚀 開始執行每日股票量化分析...")
    full_report = "📈 **【每日 AI 量化股票診斷晨報】**\n\n"
    
    for symbol in WATCH_LIST:
        print(f"🔍 分析中: {symbol}")
        data = extract_quant_features(symbol)
        if data:
            report = analyze_with_gemini(data)
            full_report += report + "\n\n---\n\n"
    
    # 推播至 Telegram
    send_telegram_message(full_report)
    print("✅ 分析完畢並已推播至 Telegram！")
