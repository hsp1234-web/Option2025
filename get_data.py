import pandas as pd
from FinMind.data import DataLoader

def test_finmind_connection():
    dl = DataLoader()

    # 測試獲取 TXO (台指選擇權) 資料
    print("正在獲取 TXO 資料範例 (2024-06-03 ~ 2024-06-05)...")
    try:
        # 使用正確的參數 option_id
        df = dl.taiwan_option_daily(
            option_id="TXO",
            start_date="2024-06-03",
            end_date="2024-06-05"
        )

        if not df.empty:
            print("成功獲取資料！")
            print("資料欄位:", df.columns.tolist())
            print("\n前 5 筆資料：")
            print(df.head())

            print("\n契約月份範例:", df['contract_date'].unique()[:5])
            print("履約價範例:", df['strike_price'].unique()[:5])
            print("Call/Put 範例:", df['call_put'].unique())
            print("交易時段範例:", df['trading_session'].unique())
        else:
            print("資料為空。可能 option_id 不對或該區間無資料。")

    except Exception as e:
        print(f"發生錯誤: {e}")

if __name__ == "__main__":
    test_finmind_connection()
