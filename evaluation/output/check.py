import pandas as pd

gt = '/Users/liusiyuan/Desktop/poly/sem6/DSAI4205/Data 3 - Huge_crash_in_the_Stock_market/stock-market-sentiment-analysis/data/processed/test_dataset.csv'
ds = '/Users/liusiyuan/Desktop/poly/sem6/DSAI4205/Data 3 - Huge_crash_in_the_Stock_market/stock-market-sentiment-analysis/evaluation/output/deepseek_think_outputs.csv'

gtdf = pd.read_csv(gt)
dsdf = pd.read_csv(ds)

count=0
for i in range(300):
    if gtdf['text_sentiment'].iloc[i]!=dsdf['text_sentiment'].iloc[i]:
        count+=1


print(count)