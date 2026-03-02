# Urban Traffic Hotspot Mining

Assignment project for Data Warehousing & Data Mining PEC-IT602B.

This project mines spatio-temporal traffic data to detect and 
predict congestion hotspots using ST-DBSCAN and an LSTM model.

## Dataset
Using METR-LA dataset. Download from:
https://github.com/liyaguang/DCRNN

Place the `.h5` file inside the `data/` folder.

## How to Run
```bash
pip install -r requirements.txt
python src/traffic_hotspot.py
```

## Results
Cluster plots saved in results/ folder after running.

## References
See report in report/ folder.
```

**Step 5 — Add requirements.txt**
```
numpy
pandas
scikit-learn
matplotlib
tensorflow
keras
h5py
scipy