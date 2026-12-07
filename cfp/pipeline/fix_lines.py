import pandas as pd, numpy as np, pyarrow.parquet as pq
G=pd.read_parquet('games.parquet')
P=pd.concat([pq.read_table(f'/home/claude/data/pbp/pbp_{y}.parquet',columns=['game_id','spread']).to_pandas().drop_duplicates('game_id') for y in range(2014,2027)])
P['game_id']=P.game_id.astype('int64'); sp=P.set_index('game_id').spread
G['sp_pbp']=G.game_id.map(sp)
bad=G.sp_pbp.notna()&G.spread.notna()&((G.spread-G.sp_pbp).abs()>7)
G.loc[bad,['spread','spread_open','spread_close','spread_pin']]=np.nan
print('dropped',bad.sum()); G.to_parquet('games.parquet')
