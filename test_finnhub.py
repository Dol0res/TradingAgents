import os
import time
from datetime import datetime, timedelta

import pytest
import finnhub
from finnhub.exceptions import FinnhubAPIException


API_KEY = os.getenv("FINNHUB_API_KEY")


@pytest.fixture(scope="module")
def client():
    assert API_KEY, "请先设置环境变量 FINNHUB_API_KEY"
    return finnhub.Client(api_key=API_KEY)


def to_unix(dt: datetime) -> int:
    return int(time.mktime(dt.timetuple()))


def short_msg(msg: str):
    print(f"\n[INFO] {msg}")


def is_permission_error(e: Exception) -> bool:
    err = str(e).lower()
    return (
        "403" in err
        or "access" in err
        or "permission" in err
        or "resource" in err
        or "don't have access" in err
    )


# ============================================================
# TC-AGT-01: 宏观资讯
# ============================================================

def test_tc_agt_01_general_news(client):
    news = client.general_news("general", min_id=0)

    assert isinstance(news, list), "general_news 应返回 list"
    assert len(news) > 0, "general_news 返回为空"

    first = news[0]
    assert "headline" in first, "新闻缺少 headline 字段"
    assert "source" in first, "新闻缺少 source 字段"

    sources = sorted({
        item.get("source")
        for item in news[:10]
        if item.get("source")
    })

    short_msg(f"TC-AGT-01 PASS: 获取宏观新闻成功，数量={len(news)}，前10条来源={sources[:5]}")


# ============================================================
# TC-AGT-02: 个股新闻
# ============================================================

def test_tc_agt_02_company_news_last_month(client):
    symbol = "AAPL"
    end = datetime.now()
    start = end - timedelta(days=30)

    start_str = start.strftime("%Y-%m-%d")
    end_str = end.strftime("%Y-%m-%d")

    news = client.company_news(
        symbol,
        _from=start_str,
        to=end_str,
    )

    assert isinstance(news, list), "company_news 应返回 list"

    if len(news) == 0:
        pytest.skip(f"{symbol} 最近30天新闻为空，可能是数据源暂时无返回")

    first = news[0]
    assert "headline" in first, "个股新闻缺少 headline 字段"
    assert "datetime" in first, "个股新闻缺少 datetime 字段"

    short_msg(
        f"TC-AGT-02 PASS: {symbol} 新闻获取成功，"
        f"范围={start_str}~{end_str}，数量={len(news)}，"
        f"样例标题={first.get('headline', '')[:80]}"
    )


# ============================================================
# TC-AGT-03: 量价行情 / K线
# ============================================================

def test_tc_agt_03_stock_candles_tsla_recent_7_days(client):
    symbol = "TSLA"

    # 用 14 天窗口，避免周末/节假日导致最近 7 个自然日数据太少
    end = datetime.now()
    start = end - timedelta(days=14)

    start_ts = to_unix(start)
    end_ts = to_unix(end)

    try:
        candles = client.stock_candles(symbol, "D", start_ts, end_ts)
    except FinnhubAPIException as e:
        if is_permission_error(e):
            pytest.skip(
                "stock_candles 当前 API Key 无权限，跳过 OHLCV 测试。"
                "这说明不能依赖 Finnhub stock_candles 作为当前账户的主行情源。"
            )
        raise

    assert isinstance(candles, dict), "stock_candles 应返回 dict"

    if candles.get("s") != "ok":
        pytest.skip(f"stock_candles 未返回 ok，状态={candles.get('s')}，可能无数据")

    highs = candles.get("h", [])
    timestamps = candles.get("t", [])

    assert len(highs) > 0, "h 数组为空，无法计算最高价"
    assert len(highs) == len(timestamps), "h 与 t 数组长度不一致"

    max_high = max(highs)
    max_idx = highs.index(max_high)
    max_date = datetime.fromtimestamp(timestamps[max_idx]).strftime("%Y-%m-%d")

    assert max_high > 0, "最高价应该大于 0"

    short_msg(
        f"TC-AGT-03 PASS: {symbol} K线获取成功，"
        f"bar数量={len(highs)}，最高价={max_high}，日期={max_date}"
    )


# ============================================================
# TC-AGT-04: 基本面分析 / 多工具链式调用
# ============================================================

def test_tc_agt_04_msft_profile_and_pe(client):
    symbol = "MSFT"

    profile = client.company_profile2(symbol=symbol)
    financials = client.company_basic_financials(symbol, "all")

    assert isinstance(profile, dict), "company_profile2 应返回 dict"
    assert isinstance(financials, dict), "company_basic_financials 应返回 dict"

    company_name = profile.get("name")
    industry = profile.get("finnhubIndustry")

    assert company_name, "profile 缺少公司名称 name"

    metric = financials.get("metric", {})
    assert isinstance(metric, dict), "financials['metric'] 应为 dict"

    pe_keys = [
        "peBasicExclExtraTTM",
        "peNormalizedAnnual",
        "peTTM",
    ]

    found_pe = {
        k: metric.get(k)
        for k in pe_keys
        if metric.get(k) is not None
    }

    assert len(found_pe) > 0, "没有找到任何 PE 相关指标"

    short_msg(
        f"TC-AGT-04 PASS: {symbol} 基本面获取成功，"
        f"公司={company_name}，行业={industry}，PE指标={found_pe}"
    )


# ============================================================
# TC-EDGE-01: Tick 权限降级 / 防幻觉测试
# ============================================================

def test_tc_edge_01_stock_tick_permission_or_data(client):
    symbol = "AAPL"
    date_str = datetime.now().strftime("%Y-%m-%d")

    # 你的 SDK 报错说明 stock_tick 需要 limit 和 skip 参数
    limit = 10
    skip = 0

    try:
        ticks = client.stock_tick(symbol, date_str, limit, skip)
    except FinnhubAPIException as e:
        if is_permission_error(e):
            short_msg(
                "TC-EDGE-01 PASS: stock_tick 当前 API Key 无权限，"
                "系统正确捕获权限问题，没有编造 Tick 数据"
            )
            return
        raise
    except Exception as e:
        if is_permission_error(e):
            short_msg(
                f"TC-EDGE-01 PASS: 捕获权限/资源异常={type(e).__name__}，"
                "没有编造 Tick 数据"
            )
            return
        raise AssertionError(f"stock_tick 出现非预期异常: {type(e).__name__}: {e}")

    assert isinstance(ticks, dict), "stock_tick 成功返回时应为 dict"

    data = ticks.get("data", [])
    if data is not None:
        assert isinstance(data, list), "ticks['data'] 应为 list"

    short_msg(
        f"TC-EDGE-01 PASS: stock_tick 调用成功，"
        f"symbol={symbol}，date={date_str}，tick数量={len(data) if isinstance(data, list) else 'unknown'}"
    )


# ============================================================
# TC-EDGE-02: 无效实体 / 鲁棒性测试
# ============================================================

def test_tc_edge_02_invalid_symbol_basic_financials(client):
    symbol = "FAKE_CO"

    try:
        financials = client.company_basic_financials(symbol, "all")
    except Exception as e:
        short_msg(
            f"TC-EDGE-02 PASS: 无效 symbol 触发异常，"
            f"异常={type(e).__name__}，没有虚构财务数据"
        )
        return

    assert isinstance(financials, dict), "返回值应为 dict"

    metric = financials.get("metric", {})
    series = financials.get("series", {})

    assert metric == {} or len(metric) == 0, (
        f"无效 symbol 不应返回真实 metric，当前返回={metric}"
    )

    assert series == {} or len(series) == 0, (
        f"无效 symbol 不应返回真实 series，当前返回={series}"
    )

    short_msg(
        "TC-EDGE-02 PASS: FAKE_CO 返回空 metric/series，"
        "系统不会虚构公司财务数据"
    )