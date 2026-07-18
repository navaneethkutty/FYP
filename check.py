import pandas as pd
import glob
import os

def audit_all_kline_datasets(root_path):
    # Defining the folders to scan based on your project structure
    dataset_types = ["training", "validation","testing"]
    assets = ["BTCUSDT", "ETHUSDT"]
    
    for dtype in dataset_types:
        folder_path = os.path.join(root_path, dtype, "extracted")
        print(f"\n{'='*20} AUDITING: {dtype.upper()} {'='*20}")
        
        asset_data = {}
        for symbol in assets:
            files = sorted(glob.glob(os.path.join(folder_path, f"{symbol}*.csv")))
            if not files:
                print(f"MISSING: No files found for {symbol} in {dtype}")
                continue
            
            dfs = []
            for f in files:
                # Detection for ms (13-digit) vs us (16-digit) timestamps
                raw_val = pd.read_csv(f, header=None, nrows=1, usecols=[0]).iloc[0, 0]
                unit = 'us' if len(str(raw_val)) >= 16 else 'ms'
                
                df = pd.read_csv(f, header=None, usecols=[0], names=['ts'])
                df['ts'] = pd.to_datetime(df['ts'], unit=unit)
                dfs.append(df)
            
            asset_data[symbol] = pd.concat(dfs).drop_duplicates('ts').set_index('ts').sort_index()

        # Check for discrepancies within this specific dataset type
        if len(asset_data) == 2:
            btc_idx = asset_data["BTCUSDT"].index
            eth_idx = asset_data["ETHUSDT"].index
            
            # Find common boundaries
            start, end = max(btc_idx.min(), eth_idx.min()), min(btc_idx.max(), eth_idx.max())
            full_range = pd.date_range(start=start, end=end, freq='1min')
            
            btc_gaps = full_range.difference(btc_idx)
            eth_gaps = full_range.difference(eth_idx)
            async_pts = btc_idx.symmetric_difference(eth_idx)

            print(f"Range: {start} to {end}")
            print(f"BTC Gaps:   {len(btc_gaps)}")
            print(f"ETH Gaps:   {len(eth_gaps)}")
            print(f"Async Pts: {len(async_pts)}")
            
            if len(btc_gaps) == 0 and len(eth_gaps) == 0 and len(async_pts) == 0:
                print(f"STATUS: {dtype.upper()} is CLEAN.")
            else:
                print(f"STATUS: {dtype.upper()} HAS DISCREPANCIES.")
def audit_fpga_ticks(folder_path):
    assets = ["BTCUSDT", "ETHUSDT"]
    
    for symbol in assets:
        files = sorted(glob.glob(os.path.join(folder_path, f"{symbol}*.csv")))
        print(f"\n--- Ticking Audit: {symbol} ---")
        
        for f in files:
            # Binance aggTrades columns: [0] tradeId, [1] price, [2] quantity, [5] timestamp
            df = pd.read_csv(f, header=None, usecols=[0, 1, 5], names=['id', 'price', 'ts'])
            
            # Check for time-travel (out of order timestamps)
            time_diffs = df['ts'].diff()
            out_of_order = (time_diffs < 0).sum()
            
            # Check for duplicate trade IDs
            dup_ids = df['id'].duplicated().sum()
            
            print(f"File: {os.path.basename(f)}")
            print(f"  Total Ticks: {len(df)}")
            print(f"  Out-of-Order: {out_of_order}")
            print(f"  Duplicate IDs: {dup_ids}")
            print(f"  Price Range: {df['price'].min()} - {df['price'].max()}")

audit_fpga_ticks("./data/fpga/extracted")
# Run from your data root
audit_all_kline_datasets("./data")