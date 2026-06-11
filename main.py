import threading
import uvicorn
import webbrowser
from app import app as dash_app
from data.generate_data import load_or_generate_data
from ml.clustering import CustomerClusterEngine
from ml.api import app as fastapi_app, set_engine

DASH_PORT = 8050
API_PORT = 8000


def run_fastapi():
    uvicorn.run(fastapi_app, host="0.0.0.0", port=API_PORT, log_level="info")


def run_dash():
    webbrowser.open_new_tab(f"http://127.0.0.1:{DASH_PORT}")
    dash_app.run(host="0.0.0.0", port=DASH_PORT, debug=False)


if __name__ == "__main__":
    print("=" * 60)
    print("  客户分群与可视化仪表板")
    print("=" * 60)

    print("\n[1/3] 加载数据中...")
    df_raw = load_or_generate_data()
    print(f"  → 已加载 {len(df_raw)} 条客户记录")

    print("[2/3] 训练聚类模型中...")
    engine = CustomerClusterEngine()
    results = engine.fit(df_raw)
    set_engine(engine)
    print(f"  → 最优 K 值: {engine.n_clusters}")
    print(f"  → 聚类完成")

    print("[3/3] 启动服务...")
    api_thread = threading.Thread(target=run_fastapi, daemon=True)
    api_thread.start()
    print(f"  → REST API:    http://127.0.0.1:{API_PORT}")
    print(f"  → API 文档:    http://127.0.0.1:{API_PORT}/docs")
    print(f"  → Dash 仪表板: http://127.0.0.1:{DASH_PORT}")
    print(f"\n浏览器将自动打开仪表板...\n")

    run_dash()