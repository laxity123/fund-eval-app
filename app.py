import streamlit as st
import pandas as pd
from datetime import datetime
from openai import OpenAI

# =========================
# 1. 页面基础设置
# =========================
st.set_page_config(page_title="公募基金投资者个性化适配评估系统", layout="wide")
st.title("公募基金投资者个性化适配评估系统（原型）")

# =========================
# 2. 数据抓取层（AKShare + 兜底）
# =========================
@st.cache_data(show_spinner=False)
def get_fund_data(fund_code: str):
    """优先用AKShare抓取，失败则返回人工/示例数据，并带时间戳与来源"""
    try:
        import akshare as ak
        # 示例：获取基金净值走势
        df = ak.fund_open_fund_info_em(symbol=fund_code, indicator="单位净值走势")
        df = df.dropna().tail(30)
        latest_nav = float(df.iloc[-1, 1])
        first_nav = float(df.iloc[0, 1])
        ret = (latest_nav - first_nav) / first_nav * 100
        nav_series = df.iloc[:, 1].astype(float)
        cummax = nav_series.cummax()
        drawdown = ((nav_series - cummax) / cummax).min() * 100
        return {
            "source": "AKShare公开接口",
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "fund_code": fund_code,
            "latest_nav": round(latest_nav, 4),
            "recent_return_pct": round(ret, 2),
            "max_drawdown_pct": round(drawdown, 2),
            "note": "近30个披露净值点统计"
        }
    except Exception as e:
        # 兜底：人工录入/示例数据（论文中注明人工来源）
        return {
            "source": "人工录入/示例兜底（接口不可用）",
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "fund_code": fund_code,
            "latest_nav": 1.2345,
            "recent_return_pct": 3.21,
            "max_drawdown_pct": -8.76,
            "note": f"AKShare抓取失败：{str(e)[:80]}"
        }

# =========================
# 3. 规则引擎：画像标签 + 风险映射
# =========================
RISK_MAP = {"保守": 1, "稳健": 2, "平衡": 3, "成长": 4, "进取": 5}

def rule_engine(risk_level: str, drawdown: float):
    """根据最大回撤粗略映射产品风险等级，并计算偏离度"""
    abs_dd = abs(drawdown)
    if abs_dd <= 2:
        prod_rank = 1
    elif abs_dd <= 5:
        prod_rank = 2
    elif abs_dd <= 10:
        prod_rank = 3
    elif abs_dd <= 15:
        prod_rank = 4
    else:
        prod_rank = 5
    user_rank = RISK_MAP[risk_level]
    deviation = prod_rank - user_rank
    if deviation > 0:
        warning = f"⚠️ 产品风险等级(R{prod_rank})高于您的承受等级(R{user_rank})，偏离度为{deviation}，需重点关注回撤风险。"
    else:
        warning = f"产品风险等级(R{prod_rank})未超过您的承受等级(R{user_rank})。"
    return prod_rank, warning

# =========================
# 4. 提示词六分区模板
# =========================
def build_prompt(profile: dict, fund_data: dict, question: str):
    return f"""【① 角色与任务界定】
你是一名客观的公募基金信息分析助手，只能基于给定数据进行解释与适配评估，不能给出买卖建议。

【② 投资者画像标签】
风险承受等级：{profile['risk_level']}
可承受亏损：{profile['loss_tolerance']}
投资期限：{profile['horizon']}
流动性要求：{profile['liquidity']}
投资经验：{profile['expertise']}
关注偏好：{profile['focus']}

【③ 基金客观数据（带时间戳与来源）】
基金代码：{fund_data['fund_code']}
数据来源：{fund_data['source']}
数据时间：{fund_data['time']}
最新单位净值：{fund_data['latest_nav']}
近阶段收益率：{fund_data['recent_return_pct']}%
最大回撤：{fund_data['max_drawdown_pct']}%
说明：{fund_data['note']}

【④ 提问原文】
{question}

【⑤ 输出要求】
请分点说明：1) 客观数据解读；2) 与投资者画像的适配度说明；3) 风险提示。所有数值必须来自上方数据，不得编造。

【⑥ 合规边界】
严禁出现“建议买入”“建议卖出”“推荐购买”“必涨”等表述，仅作客观评估。"""

# =========================
# 5. 模型调用层（有Key则调用，无Key则规则兜底演示）
# =========================
def call_llm(prompt: str, api_key: str, base_url: str, model_name: str):
    if not api_key.strip():
        return "【离线演示模式】未填写API Key。当前仅展示提示词拼接与规则引擎结果，接入大模型后将在此生成正文。"
    try:
        client = OpenAI(api_key=api_key.strip(), base_url=base_url.strip())
        resp = client.chat.completions.create(
            model=model_name.strip(),
            messages=[
                {"role": "system", "content": "你输出客观、合规，不给投资建议。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"【API调用失败】{str(e)[:120]}"

# =========================
# 6. 前端交互布局
# =========================
col1, col2 = st.columns([1, 1.4])

with col1:
    st.subheader("① 用户画像与提问输入")
    fund_code = st.text_input("基金代码", value="005827")
    question = st.text_area("您的提问", value="这只基金的波动情况适合我的投资期限和风险承受能力吗？")

    risk_level = st.selectbox("风险承受等级", ["保守", "稳健", "平衡", "成长", "进取"], index=1)
    loss_tolerance = st.selectbox("可承受亏损区间", ["低（<5%）", "中（5%-15%）", "高（>15%）"], index=1)
    horizon = st.selectbox("投资期限", ["短期（<1年）", "中期（1-3年）", "长期（>3年）"], index=1)
    liquidity = st.selectbox("流动性要求", ["低", "中", "高"], index=1)
    expertise = st.selectbox("投资经验", ["入门", "一般", "较熟悉"], index=0)
    focus = st.selectbox("关注偏好", ["费用", "业绩", "行业", "经理"], index=1)
    st.checkbox("注入合规边界（禁止建议型表述）", value=True, disabled=True)

    mode = st.radio("实验模式", ["A组：普通提问（不注入画像与数据）", "B组：注入画像+真实数据"], index=1)

    st.divider()
    st.subheader("API设置（可选）")
    api_key = st.text_input("大模型API Key", type="password")
    base_url = st.text_input("Base URL", value="https://api.deepseek.com")
    model_name = st.text_input("模型名称", value="deepseek-chat")

    run_btn = st.button("生成评估报告", type="primary")

with col2:
    st.subheader("② 客观数据与生成结果")
    fund_data = get_fund_data(fund_code)
    prod_rank, warning = rule_engine(risk_level, fund_data["max_drawdown_pct"])

    st.dataframe(pd.DataFrame([{
        "基金代码": fund_data["fund_code"],
        "数据来源": fund_data["source"],
        "数据时间": fund_data["time"],
        "最新净值": fund_data["latest_nav"],
        "近阶段收益(%)": fund_data["recent_return_pct"],
        "最大回撤(%)": fund_data["max_drawdown_pct"],
        "推断产品风险等级": f"R{prod_rank}"
    }]))

    st.info(warning)

    if run_btn:
        profile = {
            "risk_level": risk_level,
            "loss_tolerance": loss_tolerance,
            "horizon": horizon,
            "liquidity": liquidity,
            "expertise": expertise,
            "focus": focus
        }
        full_prompt = build_prompt(profile, fund_data, question)

        if mode.startswith("A组"):
            # A组只把用户原问题送给模型
            result = call_llm(question, api_key, base_url, model_name)
            st.warning("当前为A组：仅普通提问，未注入画像与真实数据")
        else:
            result = call_llm(full_prompt, api_key, base_url, model_name)
            st.success("当前为B组：已注入画像标签与带时间戳客观数据")

        st.markdown("### 生成结果")
        st.write(result)

        # 合规关键词检查
        banned = ["建议买入", "建议卖出", "推荐购买", "必涨", "稳赚"]
        hit = [w for w in banned if w in result]
        if hit:
            st.error(f"触发合规过滤词：{hit}")
        else:
            st.caption("合规检查：未出现建议性买卖表述。")

        with st.expander("查看本次注入提示词原文（用于实验记录/论文附录）"):
            st.code(full_prompt if mode.startswith("B组") else question)

st.divider()
st.caption("免责声明：本系统仅用于本科毕业论文学术研究与客观信息组织，不构成任何投资建议，不涉及真实资金交易。")