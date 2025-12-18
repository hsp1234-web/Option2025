import pandas as pd
from FinMind.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

def get_txo_data(start_date, end_date):
    """
    從 FinMind 獲取 TXO 資料並進行初步清洗
    """
    dl = DataLoader()
    print(f"正在下載資料: {start_date} ~ {end_date} ...")
    df = dl.taiwan_option_daily(
        option_id="TXO",
        start_date=start_date,
        end_date=end_date
    )

    # 只保留日盤資料
    df = df[df['trading_session'] == 'position']

    # 轉換日期格式
    df['date'] = pd.to_datetime(df['date'])
    return df

def backtest_long_strangle(df, gap=300, entry_days_before_settlement=2):
    """
    回測 Long Strangle 策略
    """
    results = []

    # 根據 contract_date 分組處理每個合約
    contracts = df['contract_date'].unique()
    print(f"共發現 {len(contracts)} 個合約，開始回測...")

    # debug_count = 0
    for contract in tqdm(contracts):
        # 取得該合約的所有資料
        contract_df = df[df['contract_date'] == contract].sort_values('date')

        # 找出該合約的所有交易日
        trading_days = contract_df['date'].unique()

        # 確保資料足夠
        if len(trading_days) < entry_days_before_settlement + 1:
            # if debug_count < 5:
            #     print(f"[{contract}] 跳過: 交易天數不足 ({len(trading_days)} < {entry_days_before_settlement + 1})")
            #     debug_count += 1
            continue

        # 定義關鍵日期
        settlement_date = trading_days[-1]
        entry_date = trading_days[-(entry_days_before_settlement + 1)]

        # 取得進場日的資料
        entry_data = contract_df[contract_df['date'] == entry_date]

        # 尋找 ATM (價平) 履約價
        # 方法：找出 Call 和 Put 價格差異最小的履約價
        # 先把 Call 和 Put 分開
        calls = entry_data[entry_data['call_put'] == 'call'].set_index('strike_price')['close']
        puts = entry_data[entry_data['call_put'] == 'put'].set_index('strike_price')['close']

        # 找交集履約價
        common_strikes = calls.index.intersection(puts.index)
        if len(common_strikes) == 0:
            # if debug_count < 5:
            #     print(f"[{contract}] 跳過: 無交集履約價")
            #     debug_count += 1
            continue

        # 計算價差絕對值
        price_diff = (calls[common_strikes] - puts[common_strikes]).abs()
        atm_strike = price_diff.idxmin()
        underlying_price_est = atm_strike # 近似標的價格

        # 決定進場履約價
        call_strike_target = atm_strike + gap
        put_strike_target = atm_strike - gap

        # 獲取進場價格
        # 使用收盤價 (close) 進行回測，確保有實際成交
        try:
            call_row = entry_data[(entry_data['strike_price'] == call_strike_target) & (entry_data['call_put'] == 'call')]
            put_row = entry_data[(entry_data['strike_price'] == put_strike_target) & (entry_data['call_put'] == 'put')]

            if call_row.empty or put_row.empty:
                # 找不到目標履約價資料
                continue

            entry_call_price = call_row.iloc[0]['close']
            entry_put_price = put_row.iloc[0]['close']

        except Exception as e:
            print(f"[{contract}] 跳過: 資料存取錯誤 {e}")
            continue

        if entry_call_price <= 0 or entry_put_price <= 0:
            # 價格為 0 代表無成交或異常，跳過
            continue

        # 取得結算日資料
        settlement_data = contract_df[contract_df['date'] == settlement_date]
        settlement_calls = settlement_data[settlement_data['call_put'] == 'call'].set_index('strike_price')
        settlement_puts = settlement_data[settlement_data['call_put'] == 'put'].set_index('strike_price')

        # 獲取結算價格 (優先使用 settlement_price，若無則用 close)
        # 注意：FinMind 最後一天的 settlement_price 通常是結算價
        try:
            exit_call_row = settlement_calls.loc[call_strike_target]
            exit_put_row = settlement_puts.loc[put_strike_target]

            exit_call_price = exit_call_row['settlement_price'] if exit_call_row['settlement_price'] > 0 else exit_call_row['close']
            exit_put_price = exit_put_row['settlement_price'] if exit_put_row['settlement_price'] > 0 else exit_put_row['close']
        except KeyError:
            # 如果結算日沒有該履約價資料 (通常不會，除非歸零後沒報價)，假設歸零
            # 但需小心，如果是價內沒資料就不對。這裡簡單假設若無資料且是價外則為0。
            # 更好的方式是看大盤指數，但這裡簡化處理：若無資料視為虧損(0)
            exit_call_price = 0
            exit_put_price = 0

        # 計算損益
        cost = entry_call_price + entry_put_price
        revenue = exit_call_price + exit_put_price
        pnl = revenue - cost
        roi = (pnl / cost) * 100 if cost > 0 else 0

        results.append({
            'contract': contract,
            'entry_date': entry_date,
            'settlement_date': settlement_date,
            'atm_strike': atm_strike,
            'call_strike': call_strike_target,
            'put_strike': put_strike_target,
            'entry_call_price': entry_call_price,
            'entry_put_price': entry_put_price,
            'cost': cost,
            'exit_call_price': exit_call_price,
            'exit_put_price': exit_put_price,
            'revenue': revenue,
            'pnl': pnl,
            'roi': roi
        })

    return pd.DataFrame(results)

def main():
    # 設定參數
    start_date = "2024-01-01"
    end_date = "2024-12-31" # 測試一年份
    gap_points = 100 # 調整為 100 點以增加成交機率 (週選 T-2 100點已算價外)
    entry_days = 2 # 結算前 2 天 (T-2)

    # 1. 獲取資料
    df = get_txo_data(start_date, end_date)

    if df.empty:
        print("未獲取到資料，結束程式。")
        return

    # 2. 執行回測
    print(f"開始回測參數: Gap={gap_points}, Entry=T-{entry_days}")
    result_df = backtest_long_strangle(df, gap=gap_points, entry_days_before_settlement=entry_days)

    if result_df.empty:
        print("回測結果為空 (可能條件過於嚴苛或資料不足)。")
        return

    # 3. 整理與輸出結果
    result_df['cumulative_pnl'] = result_df['pnl'].cumsum()

    print("\n=== 回測摘要 ===")
    print(f"總交易次數: {len(result_df)}")
    print(f"總損益 (點數): {result_df['pnl'].sum():.2f}")
    print(f"平均單筆損益: {result_df['pnl'].mean():.2f}")
    print(f"勝率: {(result_df['pnl'] > 0).mean() * 100:.2f}%")
    print(f"最大單筆獲利: {result_df['pnl'].max():.2f}")
    print(f"最大單筆虧損: {result_df['pnl'].min():.2f}")

    print("\n=== 詳細交易紀錄 (前 5 筆) ===")
    print(result_df[['contract', 'entry_date', 'cost', 'revenue', 'pnl', 'roi']].head().to_string())

    # 4. 繪圖 (累積損益)
    plt.figure(figsize=(10, 6))
    plt.plot(result_df['settlement_date'], result_df['cumulative_pnl'], marker='o')
    plt.title(f"Long Strangle Backtest (Gap={gap_points}, T-{entry_days})")
    plt.xlabel("Date")
    plt.ylabel("Cumulative PnL (Points)")
    plt.grid(True)
    plt.savefig('backtest_result.png')
    print("\n損益圖已儲存為 backtest_result.png")

if __name__ == "__main__":
    main()
