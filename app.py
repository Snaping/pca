import dash
from dash import dcc, html, Input, Output, dash_table
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

from data.generate_data import load_or_generate_data
from ml.clustering import (
    CustomerClusterEngine,
    compute_sankey_data,
    determine_optimal_k,
    FEATURE_COLUMNS,
)

df_raw = load_or_generate_data()

engine = CustomerClusterEngine()
results = engine.fit(df_raw)

optimal_k, elbow_data = engine.get_elbow_data(df_raw)
elbow_inertias = [v for _, v in elbow_data]
engine.n_clusters = optimal_k
results = engine.fit(df_raw)

app = dash.Dash(
    __name__,
    title="客户分群与可视化仪表板",
    suppress_callback_exceptions=True,
)

COLORS = px.colors.qualitative.Plotly

app.layout = html.Div(
    style={
        "fontFamily": "Segoe UI, Arial, sans-serif",
        "backgroundColor": "#f8f9fa",
        "minHeight": "100vh",
        "padding": "20px",
    },
    children=[
        html.Div(
            style={
                "maxWidth": "1400px",
                "margin": "0 auto",
            },
            children=[
                html.H1(
                    "客户分群与可视化仪表板",
                    style={
                        "color": "#2c3e50",
                        "textAlign": "center",
                        "marginBottom": "10px",
                        "fontWeight": 600,
                    },
                ),
                html.P(
                    "基于 K-Means 聚类的客户分群分析 | PCA 降维可视化 | 异常检测 | 时间演化分析",
                    style={
                        "color": "#7f8c8d",
                        "textAlign": "center",
                        "marginBottom": "30px",
                        "fontSize": "16px",
                    },
                ),
                html.Div(
                    style={
                        "backgroundColor": "white",
                        "padding": "20px",
                        "borderRadius": "12px",
                        "boxShadow": "0 2px 12px rgba(0,0,0,0.08)",
                        "marginBottom": "24px",
                    },
                    children=[
                        html.Label(
                            "聚类数目 (K值)：",
                            style={"fontWeight": 600, "fontSize": "16px", "color": "#2c3e50"},
                        ),
                        html.Div(
                            style={
                                "display": "flex",
                                "alignItems": "center",
                                "gap": "20px",
                                "marginTop": "8px",
                            },
                            children=[
                                html.Div(
                                    style={"flex": 1},
                                    children=[
                                        dcc.Slider(
                                            id="k-slider",
                                            min=1,
                                            max=10,
                                            step=1,
                                            value=optimal_k,
                                            marks={i: str(i) for i in range(1, 11)},
                                            tooltip={"placement": "bottom", "always_visible": True},
                                            updatemode="mouseup",
                                        ),
                                    ],
                                ),
                                html.Div(
                                    id="optimal-k-display",
                                    style={
                                        "backgroundColor": "#e8f4fd",
                                        "padding": "6px 16px",
                                        "borderRadius": "20px",
                                        "color": "#2980b9",
                                        "fontWeight": 600,
                                        "fontSize": "14px",
                                        "whiteSpace": "nowrap",
                                    },
                                ),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "24px"},
                    children=[
                        html.Div(
                            style={
                                "backgroundColor": "white",
                                "padding": "20px",
                                "borderRadius": "12px",
                                "boxShadow": "0 2px 12px rgba(0,0,0,0.08)",
                            },
                            children=[
                                html.H3(
                                    "PCA 降维聚类散点图",
                                    style={"color": "#2c3e50", "marginTop": 0},
                                ),
                                dcc.Graph(id="pca-scatter", config={"displayModeBar": True}),
                            ],
                        ),
                        html.Div(
                            style={
                                "backgroundColor": "white",
                                "padding": "20px",
                                "borderRadius": "12px",
                                "boxShadow": "0 2px 12px rgba(0,0,0,0.08)",
                            },
                            children=[
                                html.H3(
                                    "肘部法则 - 最优 K 值",
                                    style={"color": "#2c3e50", "marginTop": 0},
                                ),
                                dcc.Graph(id="elbow-plot", config={"displayModeBar": True}),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    style={
                        "display": "grid",
                        "gridTemplateColumns": "1fr 1fr",
                        "gap": "24px",
                        "marginTop": "24px",
                    },
                    children=[
                        html.Div(
                            style={
                                "backgroundColor": "white",
                                "padding": "20px",
                                "borderRadius": "12px",
                                "boxShadow": "0 2px 12px rgba(0,0,0,0.08)",
                            },
                            children=[
                                html.H3(
                                    "聚类中心点与业务解释",
                                    style={"color": "#2c3e50", "marginTop": 0},
                                ),
                                html.Div(id="cluster-table"),
                            ],
                        ),
                        html.Div(
                            style={
                                "backgroundColor": "white",
                                "padding": "20px",
                                "borderRadius": "12px",
                                "boxShadow": "0 2px 12px rgba(0,0,0,0.08)",
                            },
                            children=[
                                html.H3(
                                    "聚类迁移桑基图 (按月)",
                                    style={"color": "#2c3e50", "marginTop": 0},
                                ),
                                dcc.Graph(id="sankey-diagram"),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    style={
                        "backgroundColor": "white",
                        "padding": "20px",
                        "borderRadius": "12px",
                        "boxShadow": "0 2px 12px rgba(0,0,0,0.08)",
                        "marginTop": "24px",
                    },
                    children=[
                        html.H3(
                            "REST API 测试 - 预测新客户",
                            style={"color": "#2c3e50", "marginTop": 0},
                        ),
                        html.Div(
                            style={
                                "display": "flex",
                                "gap": "20px",
                                "flexWrap": "wrap",
                                "alignItems": "flex-end",
                            },
                            children=[
                                html.Div([
                                    html.Label("年消费额", style={"fontSize": "13px", "color": "#555", "display": "block"}),
                                    html.Div(
                                        style={"display": "flex", "alignItems": "center", "marginTop": "4px"},
                                        children=[
                                            html.Button("−", id={"type": "step-btn", "field": "spending", "dir": "down"},
                                                style={"width": "32px", "height": "36px", "fontSize": "18px", "fontWeight": "bold",
                                                    "backgroundColor": "#e9ecef", "border": "1px solid #ced4da",
                                                    "borderRadius": "8px 0 0 8px", "cursor": "pointer", "color": "#495057",
                                                    "display": "flex", "alignItems": "center", "justifyContent": "center",
                                                    "padding": "0", "lineHeight": "1"}),
                                            dcc.Input(id="api-spending", type="number", value=12000, min=0, step=100,
                                                style={"padding": "8px 10px", "border": "1px solid #ced4da", "borderLeft": "none",
                                                    "borderRight": "none", "width": "100px", "textAlign": "center",
                                                    "fontSize": "14px", "height": "36px", "boxSizing": "border-box"}),
                                            html.Button("+", id={"type": "step-btn", "field": "spending", "dir": "up"},
                                                style={"width": "32px", "height": "36px", "fontSize": "18px", "fontWeight": "bold",
                                                    "backgroundColor": "#e9ecef", "border": "1px solid #ced4da",
                                                    "borderRadius": "0 8px 8px 0", "cursor": "pointer", "color": "#495057",
                                                    "display": "flex", "alignItems": "center", "justifyContent": "center",
                                                    "padding": "0", "lineHeight": "1"}),
                                        ],
                                    ),
                                ]),
                                html.Div([
                                    html.Label("购买频次", style={"fontSize": "13px", "color": "#555", "display": "block"}),
                                    html.Div(
                                        style={"display": "flex", "alignItems": "center", "marginTop": "4px"},
                                        children=[
                                            html.Button("−", id={"type": "step-btn", "field": "frequency", "dir": "down"},
                                                style={"width": "32px", "height": "36px", "fontSize": "18px", "fontWeight": "bold",
                                                    "backgroundColor": "#e9ecef", "border": "1px solid #ced4da",
                                                    "borderRadius": "8px 0 0 8px", "cursor": "pointer", "color": "#495057",
                                                    "display": "flex", "alignItems": "center", "justifyContent": "center",
                                                    "padding": "0", "lineHeight": "1"}),
                                            dcc.Input(id="api-frequency", type="number", value=20, min=0, step=1,
                                                style={"padding": "8px 10px", "border": "1px solid #ced4da", "borderLeft": "none",
                                                    "borderRight": "none", "width": "100px", "textAlign": "center",
                                                    "fontSize": "14px", "height": "36px", "boxSizing": "border-box"}),
                                            html.Button("+", id={"type": "step-btn", "field": "frequency", "dir": "up"},
                                                style={"width": "32px", "height": "36px", "fontSize": "18px", "fontWeight": "bold",
                                                    "backgroundColor": "#e9ecef", "border": "1px solid #ced4da",
                                                    "borderRadius": "0 8px 8px 0", "cursor": "pointer", "color": "#495057",
                                                    "display": "flex", "alignItems": "center", "justifyContent": "center",
                                                    "padding": "0", "lineHeight": "1"}),
                                        ],
                                    ),
                                ]),
                                html.Div([
                                    html.Label("最近购买天数", style={"fontSize": "13px", "color": "#555", "display": "block"}),
                                    html.Div(
                                        style={"display": "flex", "alignItems": "center", "marginTop": "4px"},
                                        children=[
                                            html.Button("−", id={"type": "step-btn", "field": "recency", "dir": "down"},
                                                style={"width": "32px", "height": "36px", "fontSize": "18px", "fontWeight": "bold",
                                                    "backgroundColor": "#e9ecef", "border": "1px solid #ced4da",
                                                    "borderRadius": "8px 0 0 8px", "cursor": "pointer", "color": "#495057",
                                                    "display": "flex", "alignItems": "center", "justifyContent": "center",
                                                    "padding": "0", "lineHeight": "1"}),
                                            dcc.Input(id="api-recency", type="number", value=30, min=0, step=1,
                                                style={"padding": "8px 10px", "border": "1px solid #ced4da", "borderLeft": "none",
                                                    "borderRight": "none", "width": "100px", "textAlign": "center",
                                                    "fontSize": "14px", "height": "36px", "boxSizing": "border-box"}),
                                            html.Button("+", id={"type": "step-btn", "field": "recency", "dir": "up"},
                                                style={"width": "32px", "height": "36px", "fontSize": "18px", "fontWeight": "bold",
                                                    "backgroundColor": "#e9ecef", "border": "1px solid #ced4da",
                                                    "borderRadius": "0 8px 8px 0", "cursor": "pointer", "color": "#495057",
                                                    "display": "flex", "alignItems": "center", "justifyContent": "center",
                                                    "padding": "0", "lineHeight": "1"}),
                                        ],
                                    ),
                                ]),
                                html.Button(
                                    "预测",
                                    id="api-predict-btn",
                                    style={
                                        "padding": "10px 28px",
                                        "backgroundColor": "#3498db",
                                        "color": "white",
                                        "border": "none",
                                        "borderRadius": "8px",
                                        "cursor": "pointer",
                                        "fontWeight": 600,
                                        "fontSize": "14px",
                                        "height": "36px",
                                    },
                                ),
                            ],
                        ),
                        html.Div(
                            id="api-result",
                            style={
                                "marginTop": "16px",
                                "padding": "16px",
                                "backgroundColor": "#f0f7ff",
                                "borderRadius": "8px",
                                "border": "1px solid #d0e3f7",
                                "fontSize": "14px",
                                "lineHeight": "1.8",
                            },
                        ),
                    ],
                ),
            ],
        ),
    ],
)


@app.callback(
    [
        Output("pca-scatter", "figure"),
        Output("elbow-plot", "figure"),
        Output("cluster-table", "children"),
        Output("sankey-diagram", "figure"),
        Output("optimal-k-display", "children"),
    ],
    [Input("k-slider", "value")],
)
def update_dashboard(k_value):
    if k_value is None:
        k_value = optimal_k

    engine.n_clusters = k_value
    fitted = engine.fit(df_raw)

    pca_fig = create_pca_scatter(fitted, k_value)
    elbow_fig = create_elbow_chart(elbow_inertias)
    table = create_cluster_table(k_value)
    sankey_fig = create_sankey_chart(k_value)

    opt_text = f"肘部推荐 K={optimal_k} | 当前 K={k_value}"
    return pca_fig, elbow_fig, table, sankey_fig, opt_text


def create_pca_scatter(fitted, k_value):
    fig = go.Figure()

    cluster_colors = {i: COLORS[i % len(COLORS)] for i in range(k_value)}

    for cluster_id in range(k_value):
        mask = fitted["Cluster"] == cluster_id
        cluster_df = fitted[mask & ~fitted["IsAnomaly"]]
        fig.add_trace(
            go.Scatter(
                x=cluster_df["PC1"],
                y=cluster_df["PC2"],
                mode="markers",
                name=f"簇 {cluster_id}",
                marker=dict(
                    size=6,
                    color=cluster_colors[cluster_id],
                    opacity=0.7,
                    line=dict(width=0.5, color="white"),
                ),
                hovertemplate=(
                    "客户ID: %{customdata[0]}<br>"
                    "年消费: %{customdata[1]:.0f}<br>"
                    "频次: %{customdata[2]:.1f}<br>"
                    "最近购买: %{customdata[3]:.0f}天<br>"
                    "<extra></extra>"
                ),
                customdata=cluster_df[["CustomerID", "AnnualSpending", "Frequency", "Recency"]].values,
            )
        )

    anomaly_mask = fitted["IsAnomaly"]
    if anomaly_mask.any():
        anomaly_df = fitted[anomaly_mask]
        fig.add_trace(
            go.Scatter(
                x=anomaly_df["PC1"],
                y=anomaly_df["PC2"],
                mode="markers",
                name="异常客户",
                marker=dict(
                    size=10,
                    color="red",
                    symbol="x",
                    line=dict(width=2, color="darkred"),
                ),
                hovertemplate=(
                    "⚠️ 异常客户<br>"
                    "客户ID: %{customdata[0]}<br>"
                    "年消费: %{customdata[1]:.0f}<br>"
                    "频次: %{customdata[2]:.1f}<br>"
                    "最近购买: %{customdata[3]:.0f}天<br>"
                    "<extra></extra>"
                ),
                customdata=anomaly_df[["CustomerID", "AnnualSpending", "Frequency", "Recency"]].values,
            )
        )

    fig.update_layout(
        xaxis_title="主成分 1 (PC1)",
        yaxis_title="主成分 2 (PC2)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=30, b=20),
        plot_bgcolor="#fafafa",
        hovermode="closest",
        height=450,
    )
    fig.update_xaxes(zeroline=False, showgrid=True, gridcolor="#eee")
    fig.update_yaxes(zeroline=False, showgrid=True, gridcolor="#eee")
    return fig


def create_elbow_chart(inertias):
    ks = list(range(1, len(inertias) + 1))
    vals = inertias

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ks,
            y=vals,
            mode="lines+markers",
            marker=dict(size=8, color="#3498db"),
            line=dict(color="#3498db", width=2),
            name="惯性 (Inertia)",
        )
    )

    fig.add_vline(
        x=optimal_k,
        line_dash="dash",
        line_color="red",
        annotation_text=f"最优 K={optimal_k}",
        annotation_position="top right",
        annotation_font=dict(color="red", size=13),
    )

    fig.update_layout(
        xaxis_title="K (聚类数目)",
        yaxis_title="惯性 (Inertia)",
        margin=dict(l=20, r=20, t=30, b=20),
        plot_bgcolor="#fafafa",
        height=450,
        showlegend=False,
    )
    fig.update_xaxes(zeroline=False, showgrid=True, gridcolor="#eee", dtick=1)
    fig.update_yaxes(zeroline=False, showgrid=True, gridcolor="#eee")
    return fig


def create_cluster_table(k_value):
    centers = engine.get_cluster_centers(original_scale=True)

    df_table = pd.DataFrame(centers)
    df_table["AnnualSpending"] = df_table["AnnualSpending"].apply(lambda x: f"¥{x:,.0f}")
    df_table["Frequency"] = df_table["Frequency"].apply(lambda x: f"{x:.1f} 次/年")
    df_table["Recency"] = df_table["Recency"].apply(lambda x: f"{x:.0f} 天")

    display_df = df_table.rename(
        columns={
            "cluster": "簇 ID",
            "label": "业务标签",
            "description": "解释说明",
            "AnnualSpending": "年消费额",
            "Frequency": "购买频次",
            "Recency": "最近购买(天)",
        }
    )[["簇 ID", "业务标签", "解释说明", "年消费额", "购买频次", "最近购买(天)"]]

    return dash_table.DataTable(
        columns=[{"name": c, "id": c} for c in display_df.columns],
        data=display_df.to_dict("records"),
        style_table={"overflowX": "auto"},
        style_header={
            "backgroundColor": "#2c3e50",
            "color": "white",
            "fontWeight": 600,
            "textAlign": "center",
        },
        style_cell={
            "textAlign": "center",
            "padding": "10px 14px",
            "fontSize": "14px",
            "border": "1px solid #e8e8e8",
        },
        style_data_conditional=[
            {
                "if": {"row_index": "odd"},
                "backgroundColor": "#f8f9fa",
            },
            {
                "if": {"column_id": "业务标签"},
                "fontWeight": 600,
                "color": "#2c3e50",
            },
        ],
    )


def create_sankey_chart(k_value):
    sankey = compute_sankey_data(df_raw, FEATURE_COLUMNS, n_clusters=k_value)

    def extract_month(label):
        parts = label.split("_")
        month_part = parts[0]
        return month_part.replace("第", "").replace("月", "")

    def cluster_id(label):
        parts = label.split("_")
        return int(parts[1].replace("簇", ""))

    node_labels = []
    for node in sankey["nodes"]:
        m = extract_month(node)
        c = cluster_id(node)
        node_labels.append(f"M{m}-C{c}")

    cluster_colors_map = {i: COLORS[i % len(COLORS)] for i in range(k_value)}

    link_colors = []
    for link in sankey["links"]:
        source_c = cluster_id(link["source_label"])
        link_colors.append(cluster_colors_map.get(source_c, "#ccc"))

    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(
                    pad=15,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=node_labels,
                    color=sankey["node_colors"],
                    hovertemplate="%{label}<extra></extra>",
                ),
                link=dict(
                    source=[l["source_idx"] for l in sankey["links"]],
                    target=[l["target_idx"] for l in sankey["links"]],
                    value=[l["value"] for l in sankey["links"]],
                    color=link_colors,
                    hovertemplate="%{source.label} → %{target.label}<br>迁移客户数: %{value}<extra></extra>",
                ),
            )
        ]
    )

    fig.update_layout(
        margin=dict(l=20, r=20, t=30, b=20),
        height=450,
        font=dict(size=11),
    )
    return fig


@app.callback(
    Output("api-result", "children"),
    [Input("api-predict-btn", "n_clicks")],
    [
        dash.dependencies.State("api-spending", "value"),
        dash.dependencies.State("api-frequency", "value"),
        dash.dependencies.State("api-recency", "value"),
    ],
)
def predict_api(n_clicks, spending, frequency, recency):
    if n_clicks is None or n_clicks == 0:
        return '输入客户特征后点击"预测"按钮查看结果。'

    if any(v is None for v in [spending, frequency, recency]):
        return html.Span("请输入有效的数值", style={"color": "red", "fontWeight": 600})

    try:
        result = engine.predict({
            "AnnualSpending": float(spending),
            "Frequency": float(frequency),
            "Recency": float(recency),
        })
        return html.Div(
            children=[
                html.P(
                    [html.Strong("预测结果："), html.Span("该客户属于", style={"marginLeft": "8px"})],
                ),
                html.Div(
                    style={
                        "display": "flex",
                        "flexWrap": "wrap",
                        "gap": "16px",
                        "marginTop": "8px",
                    },
                    children=[
                        html.Span(
                            f"🏷️ 所属簇: 簇 {result['cluster']}",
                            style={
                                "backgroundColor": COLORS[result["cluster"] % len(COLORS)],
                                "color": "white",
                                "padding": "4px 14px",
                                "borderRadius": "16px",
                                "fontWeight": 600,
                            },
                        ),
                        html.Span(
                            f"📌 业务标签: {result['cluster_label']}",
                            style={"fontWeight": 600},
                        ),
                        html.Span(
                            f"📏 距中心距离: {result['distance_to_center']:.2f}",
                        ),
                    ],
                ),
                html.Div(
                    style={
                        "marginTop": "12px",
                        "padding": "12px",
                        "backgroundColor": "#eaf7ea",
                        "borderRadius": "8px",
                        "fontSize": "13px",
                    },
                    children=[
                        html.Strong("最近中心点 (原始尺度)："),
                        html.Br(),
                        f"年消费额: ¥{result['nearest_center_original_scale']['AnnualSpending']:,.0f}",
                        html.Br(),
                        f"购买频次: {result['nearest_center_original_scale']['Frequency']:.1f} 次/年",
                        html.Br(),
                        f"最近购买: {result['nearest_center_original_scale']['Recency']:.0f} 天",
                    ],
                ),
            ]
        )
    except Exception as e:
        return html.Span(f"预测失败: {str(e)}", style={"color": "red"})


@app.callback(
    [
        Output("api-spending", "value", allow_duplicate=True),
        Output("api-frequency", "value", allow_duplicate=True),
        Output("api-recency", "value", allow_duplicate=True),
    ],
    Input({"type": "step-btn", "field": dash.ALL, "dir": dash.ALL}, "n_clicks"),
    [
        dash.State("api-spending", "value"),
        dash.State("api-frequency", "value"),
        dash.State("api-recency", "value"),
    ],
    prevent_initial_call=True,
)
def handle_step_buttons(n_clicks_list, spending, frequency, recency):
    triggered = dash.ctx.triggered_id
    if not triggered or not isinstance(triggered, dict):
        raise dash.exceptions.PreventUpdate

    field = triggered["field"]
    direction = triggered["dir"]
    steps = {"spending": 100, "frequency": 1, "recency": 1}
    step = steps.get(field, 1)
    delta = step if direction == "up" else -step

    current = {"spending": spending, "frequency": frequency, "recency": recency}
    val = current.get(field, 0)
    if val is None:
        val = 0
    new_val = max(0, val + delta)

    return (
        new_val if field == "spending" else spending,
        new_val if field == "frequency" else frequency,
        new_val if field == "recency" else recency,
    )


server = app.server