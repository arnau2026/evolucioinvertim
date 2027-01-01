from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

FILE = Path(__file__).with_name('Longs y shorts 1 1 1.xlsx')
HEDGE_MULTIPLIER = 2.0
LONG_WEIGHT = 1 / 8
HEDGED_WEIGHT = .75 / 8
st.set_page_config(page_title='Rentabilidad de la cartera', page_icon='📈', layout='wide', initial_sidebar_state='collapsed')
st.markdown('''<style>:root{color-scheme:light!important}.block-container{max-width:1450px;padding-top:1.2rem} [data-testid="stSidebar"],[data-testid="collapsedControl"]{display:none!important} [data-testid="stMetric"]{border:1px solid #e2e8f0;border-radius:14px;padding:14px} .section{color:#64748b;font-weight:750;letter-spacing:.08em;margin:1rem 0 .5rem}</style>''', unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data(path):
    df = pd.read_excel(path, engine='openpyxl')
    df.columns = df.columns.astype(str).str.strip().str.upper()
    if not {'SYMBOL', 'TRADE', 'DATE', 'EXIT DATE'}.issubset(df.columns):
        raise ValueError('El Excel debe tener Symbol, Trade, Date y Exit date.')
    df = df[['SYMBOL', 'TRADE', 'DATE', 'EXIT DATE']].copy()
    df.columns = ['ticker', 'side', 'entry', 'exit']
    df = df.dropna(subset=['ticker', 'entry'])
    df['ticker'] = df['ticker'].astype(str).str.strip().str.upper().replace({'SATS': 'ECHO'})
    df['side'] = df['side'].astype(str).str.strip().str.upper().str.replace(r'^OPEN\s+', '', regex=True)
    df['entry'] = pd.to_datetime(df['entry'], errors='coerce').dt.normalize()
    df['exit'] = pd.to_datetime(df['exit'], errors='coerce').dt.normalize()
    if df.entry.isna().any() or not df.side.isin(['LONG', 'SHORT']).all():
        raise ValueError('Fechas o tipos de operación inválidos.')
    if not df.loc[df.side.eq('SHORT'), 'ticker'].eq('QQQ').all():
        raise ValueError('Solo se admiten coberturas Short QQQ.')
    if (df.exit.notna() & (df.exit < df.entry)).any():
        raise ValueError('Hay operaciones cuyo cierre es anterior a su apertura.')
    return df.sort_values('entry', kind='stable').reset_index(drop=True)

@st.cache_data(ttl=3600, show_spinner=False)
def get_prices(tickers, start, end):
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False, threads=True)
    if raw.empty:
        raise ValueError('Yahoo Finance no ha devuelto precios.')
    prices = raw['Close'] if isinstance(raw.columns, pd.MultiIndex) else raw[['Close']].rename(columns={'Close': tickers[0]})
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
    return prices.sort_index().ffill().dropna(how='all')

def session(d, index):
    if pd.isna(d):
        return pd.NaT
    candidates = index[index >= pd.Timestamp(d)]
    return candidates[0] if len(candidates) else pd.NaT

def simulate(trades, prices, hedged):
    """Índice base 100. Ocho plazas con peso inicial fijo y sin rebalanceo.

    Cada compra ocupa una plaza y recibe 1/8 (verde) o 0.75/8 (lila)
    del índice en ese momento. Las posiciones existentes no se modifican.
    Al cerrar, el importe de la posición pasa al efectivo. Si no hay ningún
    Long, la exposición pasa a QQQ hasta la siguiente compra.
    Los cortos QQQ mantienen unidades fijas desde su apertura hasta su cierre.
    """
    idx = prices.index
    longs = trades[trades.side.eq('LONG')]
    shorts = trades[trades.side.eq('SHORT')] if hedged else trades.iloc[0:0]
    buys, sells, opens, closes = {}, {}, {}, {}
    for i, r in longs.iterrows():
        b, e = session(r.entry, idx), session(r.exit, idx)
        if pd.notna(b):
            buys.setdefault(b, []).append((i, r.ticker))
        if pd.notna(e):
            sells.setdefault(e, []).append(i)
    for i, r in shorts.iterrows():
        b, e = session(r.entry, idx), session(r.exit, idx)
        if pd.notna(b):
            opens.setdefault(b, []).append(i)
        if pd.notna(e):
            closes.setdefault(e, []).append(i)

    positions, active_shorts, hedge_log = {}, {}, {}
    cash, fallback_units = 100.0, 0.0
    exposure = .75 if hedged else 1.0
    slot_weight = HEDGED_WEIGHT if hedged else LONG_WEIGHT
    records = []

    for d in idx:
        row = prices.loc[d]
        qqq = float(row['QQQ'])
        if not np.isfinite(qqq) or qqq <= 0:
            raise ValueError(f'Precio QQQ inválido: {d:%d/%m/%Y}')

        # Resultado diario de las coberturas, sin rebalancear acciones.
        for pos in active_shorts.values():
            cash += pos['units'] * (pos['previous'] - qqq)
            pos['previous'] = qqq
        for i in closes.get(d, []):
            if i in active_shorts:
                pos = active_shorts.pop(i)
                hedge_log[i]['pnl_indice'] = pos['units'] * (pos['entry_price'] - qqq)

        # Ventas primero: liberan plazas para compras en la misma sesión.
        for i in sells.get(d, []):
            pos = positions.pop(i, None)
            if pos is not None:
                cash += pos['units'] * float(row[pos['ticker']])

        new_buys = buys.get(d, [])
        if new_buys and fallback_units:
            cash += fallback_units * qqq
            fallback_units = 0.0

        if len(positions) + len(new_buys) > 8:
            raise ValueError(f'Más de 8 Longs activos el {d:%d/%m/%Y}.')

        # La referencia para cada plaza es el patrimonio de esta sesión.
        equity_before = cash + sum(pos['units'] * float(row[pos['ticker']]) for pos in positions.values())
        # Sin vender posiciones existentes, una plaza nueva no puede gastar más
        # efectivo del disponible. Se limita la asignación si fuera necesario.
        allocation = min(equity_before * slot_weight, max(cash, 0.0) / len(new_buys)) if new_buys else 0.0
        for i, ticker in new_buys:
            price = float(row[ticker])
            if not np.isfinite(price) or price <= 0:
                raise ValueError(f'Precio inválido {ticker}: {d:%d/%m/%Y}')
            positions[i] = {'ticker': ticker, 'units': allocation / price}
            cash -= allocation

        # QQQ únicamente cuando las ocho plazas están vacías.
        if not positions and fallback_units == 0:
            total = cash
            fallback_units = total * exposure / qqq
            cash = total * (1 - exposure)

        equity = cash + fallback_units * qqq + sum(
            pos['units'] * float(row[pos['ticker']]) for pos in positions.values()
        )
        if equity <= 0:
            raise ValueError(f'Índice no positivo: {d:%d/%m/%Y}')

        for i in opens.get(d, []):
            units = 1.5 * equity / qqq
            active_shorts[i] = {'units': units, 'previous': qqq, 'entry_price': qqq}
            hedge_log[i] = {'entry': d, 'exposicion': 1.5, 'entry_price': qqq}
        records.append((d, equity, len(positions)))

    result = pd.DataFrame(records, columns=['Fecha', 'Índice', 'Nº Longs']).set_index('Fecha')
    return result, hedge_log

# Nombres conocidos; si Yahoo no aporta metadatos, se conserva el ticker.
INSTRUMENT_NAMES = {
    'QQQ':'Invesco QQQ Trust', 'PANW':'Palo Alto Networks', 'CRWD':'CrowdStrike',
    'AMD':'Advanced Micro Devices', 'HPE':'Hewlett Packard Enterprise', 'KVUE':'Kenvue',
    'MRVL':'Marvell Technology', 'MRNA':'Moderna', 'DELL':'Dell Technologies',
    'INTC':'Intel', 'COHR':'Coherent', 'STX':'Seagate Technology', 'MU':'Micron Technology',
    'SNDK':'Sandisk', 'LITE':'Lumentum', 'CIEN':'Ciena', 'WDC':'Western Digital',
    'ECHO':'EchoStar', 'BE':'Bloom Energy', 'CVNA':'Carvana', 'TPR':'Tapestry',
    'NBIS':'Nebius', 'GEV':'GE Vernova', 'AXON':'Axon Enterprise', 'TPL':'Texas Pacific Land',
    'UAL':'United Airlines', 'RDDT':'Reddit', 'HOOD':'Robinhood Markets',
    'PLTR':'Palantir Technologies', 'RKLB':'Rocket Lab', 'HAL':'Halliburton',
    'APP':'AppLovin', 'NVDA':'NVIDIA', 'VST':'Vistra', 'MSTR':'Strategy',
    'COIN':'Coinbase', 'JBL':'Jabil', 'VRT':'Vertiv', 'RCL':'Royal Caribbean',
    'PHM':'PulteGroup', 'SHOP':'Shopify', 'META':'Meta Platforms',
    'GE':'GE Aerospace', 'WYNN':'Wynn Resorts', 'LVS':'Las Vegas Sands',
    'STLD':'Steel Dynamics', 'FICO':'Fair Isaac', 'PDD':'PDD Holdings',
    'ALNY':'Alnylam Pharmaceuticals', 'ERIE':'Erie Indemnity', 'CEG':'Constellation Energy',
    'SMCI':'Super Micro Computer', 'FSLR':'First Solar', 'MPC':'Marathon Petroleum',
    'EXE':'Expand Energy', 'MCK':'McKesson', 'VLO':'Valero Energy', 'EQT':'EQT',
    'OXY':'Occidental Petroleum', 'CF':'CF Industries', 'MOS':'Mosaic',
    'APA':'APA', 'COP':'ConocoPhillips', 'FANG':'Diamondback Energy',
    'TRGP':'Targa Resources', 'F':'Ford Motor', 'DDOG':'Datadog',
    'DVN':'Devon Energy', 'IEX':'IDEX', 'FTNT':'Fortinet',
    'BX':'Blackstone', 'IT':'Gartner',
}

def operation_history(trades, prices, side):
    rows=[]
    for _, trade in trades.loc[trades.side.eq(side)].iterrows():
        ticker=trade.ticker
        entry=session(trade.entry,prices.index)
        exit_session=session(trade.exit,prices.index) if pd.notna(trade.exit) else pd.NaT
        final=prices.index[-1] if pd.isna(exit_session) else exit_session
        entry_price=float(prices.at[entry,ticker]) if pd.notna(entry) else np.nan
        exit_price=float(prices.at[final,ticker]) if pd.notna(entry) else np.nan
        if np.isfinite(entry_price) and entry_price>0 and np.isfinite(exit_price):
            performance=(exit_price/entry_price-1) if side=='LONG' else (entry_price-exit_price)/entry_price
        else:
            performance=np.nan
        rows.append({'Ticker':ticker,'Nombre':INSTRUMENT_NAMES.get(ticker,ticker),
                     'Fecha compra':trade.entry.strftime('%d/%m/%Y'),
                     'Fecha venta':trade.exit.strftime('%d/%m/%Y') if pd.notna(trade.exit) else '-',
                     'Duración (días)':(final-entry).days if pd.notna(entry) else np.nan,
                     'Rentabilidad':performance,'_fecha':trade.entry})
    return pd.DataFrame(rows).sort_values('_fecha',ascending=False).drop(columns='_fecha')


def stats(series):
    series = series.dropna()
    if len(series) < 2 or series.iloc[0] <= 0:
        return np.nan, np.nan, np.nan, np.nan
    ret = series.iloc[-1] / series.iloc[0] - 1
    dd = (series / series.cummax() - 1).min()
    years = (series.index[-1] - series.index[0]).days / 365.25
    cagr = (series.iloc[-1] / series.iloc[0]) ** (1 / years) - 1 if years > 0 and series.iloc[-1] > 0 else np.nan
    ratio = cagr / abs(dd) if dd < 0 and pd.notna(cagr) else np.nan
    return ret, dd, cagr, ratio

def pct(v):
    return 'N/D' if pd.isna(v) else f'{v:+.2%}'

def rat(v):
    return 'N/D' if pd.isna(v) or not np.isfinite(v) else f'{v:.2f}x'

def chart_layout(fig, title, axis, money=False, height=500):
    fig.update_layout(height=height, title=title, paper_bgcolor='white', plot_bgcolor='#f8fafc',
        font=dict(color='#334155'), margin=dict(l=30, r=15, t=80, b=30), hovermode='x unified',
        legend=dict(orientation='h', y=1.02, x=1, xanchor='right'),
        xaxis=dict(showgrid=False), yaxis=dict(title=axis, gridcolor='#dbe3eb',
        tickprefix='$' if money else '', ticksuffix='' if money else '%'))

st.title('Rentabilidad de la cartera')
st.caption('Estrategia sin cobertura : 100% valor de mercado\n\nEstrategia con coberturas: 75% valor de mercado. 25% Cash. Cobertura QQQ ×2 sobre el 75% (150% del valor de mercado).')
left, right = st.columns([8, 1.5], vertical_alignment='bottom')
with left:
    period = st.radio('Periodo', ['2022', '2023', '2024', '2025', '2026', 'COMPLETO'], index=5, horizontal=True, label_visibility='collapsed')
with right:
    if st.button('↻ Actualizar', type='primary', use_container_width=True):
        st.cache_data.clear()
        st.rerun()
try:
    trades = load_data(FILE)
    today = pd.Timestamp(datetime.now(ZoneInfo('Europe/Madrid')).date())
    tickers = tuple(sorted(set(trades.ticker) | {'QQQ', 'SPY'}))
    start = (trades.entry.min() - pd.Timedelta(days=10)).strftime('%Y-%m-%d')
    prices = get_prices(tickers, start, (today + pd.Timedelta(days=2)).strftime('%Y-%m-%d'))
    missing = [t for t in tickers if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        raise ValueError('Faltan precios para: ' + ', '.join(missing))
    first = session(trades.entry.min(), prices.index)
    prices = prices.loc[first:]
    green, _ = simulate(trades, prices, False)
    purple, hedge_log = simulate(trades, prices, True)
    spy = 100 * prices['SPY'] / prices['SPY'].iloc[0]
    qqq = 100 * prices['QQQ'] / prices['QQQ'].iloc[0]
    all_eq = pd.concat([green['Índice'].rename('Cartera'), purple['Índice'].rename('Cartera + coberturas'),
                        spy.rename('S&P 500'), qqq.rename('Nasdaq 100')], axis=1).dropna()
    view = all_eq if period == 'COMPLETO' else all_eq.loc[all_eq.index.year == int(period)]
    if len(view) < 2:
        raise ValueError('No hay suficientes sesiones en el periodo seleccionado.')
    colors = ['#087f8c', '#6f2dbd', '#e07a3f', '#2563eb']
    labels = ['Cartera sin coberturas', 'Cartera + coberturas ×2', 'S&P 500', 'Nasdaq 100']
    performance = (view / view.iloc[0] - 1) * 100
    fig = go.Figure()
    for col, color, label in zip(performance.columns, colors, labels):
        fig.add_trace(go.Scatter(x=performance.index, y=performance[col], name=label,
                                 line=dict(color=color, width=2.7),
                                 hovertemplate='%{x|%d/%m/%Y}<br>%{y:+.2f}%<extra></extra>'))
    chart_layout(fig, f'Rentabilidad acumulada · {period}', 'Rentabilidad (%)', False, 560)
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    for col, label in zip(view.columns, labels):
        _, dd, cagr, ratio = stats(view[col])
        st.markdown(f'<div class="section">{label}</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.metric(f'CAGR {period}', pct(cagr))
        b.metric('Drawdown máximo', pct(dd))
        c.metric('CAGR / Drawdown', rat(ratio))
    draw = view / view.cummax() - 1
    fig = go.Figure()
    for col, color, label in zip(draw.columns, colors, labels):
        fig.add_trace(go.Scatter(x=draw.index, y=100 * draw[col], name=label, line=dict(color=color, width=2.5)))
    chart_layout(fig, f'Curva de drawdown · {period}', 'Drawdown', height=430)
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    for side, title in [('LONG', 'Histórico de operaciones Long'),
                        ('SHORT', 'Histórico de operaciones Short QQQ')]:
        st.subheader(title)
        history=operation_history(trades, prices, side)
        st.dataframe(history.style.format({'Rentabilidad':pct,
                                           'Duración (días)':lambda v: f'{int(v)}' if pd.notna(v) else '-'}),
                     use_container_width=True,hide_index=True)
except Exception as exc:
    st.error(f'No se ha podido generar el dashboard: {exc}')
    st.exception(exc)
