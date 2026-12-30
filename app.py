from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

DEFAULT_FILE = Path(__file__).with_name('Longs y shorts 1.xlsx')
INITIAL_CAPITAL = 100_000.0
CASH_RESERVE = 0.25
MAX_POSITIONS = 8
DEFAULT_HEDGE_MULTIPLIER = 2.0
TZ = ZoneInfo('Europe/Madrid')
BENCHMARKS = {'S&P 500': 'SPY', 'Nasdaq 100': 'QQQ', }
COLORS = {'Cartera': '#087f8c', 'Cartera + coberturas': '#6f2dbd', 'S&P 500': '#e07a3f', 'Nasdaq 100': '#2563eb'}

st.set_page_config(page_title='Rentabilidad de la cartera', page_icon='📈', layout='wide', initial_sidebar_state='collapsed')
st.markdown('''<style>
:root{color-scheme:light!important}html,body,[data-testid="stAppViewContainer"],.stApp{background:#fff!important;color:#172033!important}
[data-testid="stSidebar"],[data-testid="collapsedControl"]{display:none!important}
.block-container{padding-top:1.2rem;padding-bottom:2.5rem;max-width:1450px}
h1{font-size:2rem!important;color:#132238!important;letter-spacing:-.03em}
[data-testid="stMetric"]{background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:14px 16px;box-shadow:0 4px 14px rgba(15,23,42,.055)}
[data-testid="stMetricLabel"] p{color:#64748b!important}[data-testid="stMetricValue"]{color:#172033!important;font-weight:750}
div[role="radiogroup"]{gap:.35rem;flex-wrap:wrap!important}
div[role="radiogroup"] label{background:#f1f5f9!important;border:1px solid #cbd5e1!important;border-radius:10px!important;padding:.34rem .72rem!important;min-width:60px!important;justify-content:center!important}
div[role="radiogroup"] label p,div[role="radiogroup"] label span{color:#172033!important;font-weight:700!important;opacity:1!important}
div[role="radiogroup"] label:has(input:checked){background:#143d59!important;border-color:#143d59!important}
div[role="radiogroup"] label:has(input:checked) p,div[role="radiogroup"] label:has(input:checked) span{color:#fff!important}
.section{font-size:.82rem;color:#64748b;text-transform:uppercase;letter-spacing:.08em;font-weight:750;margin:.8rem 0 .55rem}
</style>''', unsafe_allow_html=True)


def money(v, signed=False):
    return 'N/D' if pd.isna(v) else f"{'+' if signed and v > 0 else ''}${v:,.0f}"


def pct(v):
    return 'N/D' if pd.isna(v) else f'{v:+.2%}'


def ratio(v):
    return 'N/D' if pd.isna(v) or not np.isfinite(v) else f'{v:.2f}x'


def next_session(date, sessions):
    if pd.isna(date):
        return pd.NaT
    i = sessions.searchsorted(pd.Timestamp(date))
    return sessions[i] if i < len(sessions) else pd.NaT


def read_trades(source):
    df = pd.read_excel(source, engine='openpyxl')
    df.columns = [str(c).strip().lower() for c in df.columns]
    required = {'symbol', 'trade', 'date', 'exit date'}
    if not required.issubset(df.columns):
        raise ValueError('El Excel debe tener las columnas Symbol, Trade, Date y Exit date.')
    df = df[['symbol', 'trade', 'date', 'exit date']].copy()
    df.columns = ['Ticker', 'Tipo', 'Entrada', 'Salida']
    df['Ticker'] = df['Ticker'].astype(str).str.strip().str.upper().replace({'SATS': 'ECHO'})
    df['Tipo'] = df['Tipo'].astype(str).str.strip().str.lower()
    df['Entrada'] = pd.to_datetime(df['Entrada'], errors='coerce').dt.normalize()
    df['Salida'] = pd.to_datetime(df['Salida'], errors='coerce').dt.normalize()
    df = df[df['Tipo'].isin(['long', 'short']) & df['Entrada'].notna() & df['Ticker'].ne('NAN')].reset_index(drop=True)
    if df.empty:
        raise ValueError('No hay operaciones válidas.')
    if (df.loc[df['Tipo'].eq('short'), 'Ticker'] != 'QQQ').any():
        raise ValueError('El modelo solo admite coberturas Short en QQQ.')
    df['ID'] = np.arange(len(df))
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def get_prices(tickers, start, end):
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True,
                      progress=False, threads=True, timeout=30)
    if raw.empty:
        raise ValueError('Yahoo Finance no ha devuelto cotizaciones.')
    if isinstance(raw.columns, pd.MultiIndex):
        px = raw['Close'].copy()
    else:
        px = raw[['Close']].rename(columns={'Close': tickers[0]})
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    px = px.sort_index().dropna(how='all')
    return px


def prepare_events(trades, sessions, today):
    t = trades.copy()
    t['Sesión entrada'] = t['Entrada'].map(lambda d: next_session(d, sessions) if d <= today else pd.NaT)
    t['Sesión salida'] = t['Salida'].map(lambda d: next_session(d, sessions) if pd.notna(d) and d <= today else pd.NaT)
    bad = t[t['Sesión entrada'].notna() & t['Sesión salida'].notna() & (t['Sesión salida'] < t['Sesión entrada'])]
    if not bad.empty:
        raise ValueError('Hay operaciones cuya salida precede a la entrada.')
    return t


def backtest(trades, prices, capital, today, hedge_multiplier):
    sessions = prices.index[prices.index <= today]
    t = prepare_events(trades, sessions, today)
    longs = t[t['Tipo'].eq('long') & t['Sesión entrada'].notna()].copy()
    shorts = t[t['Tipo'].eq('short') & t['Sesión entrada'].notna()].copy()
    if longs.empty:
        raise ValueError('No hay compras Long dentro de las sesiones disponibles.')
    first = min(t['Sesión entrada'].dropna())
    sessions = sessions[sessions >= first]
    # Cada posición nueva ocupa uno de ocho slots. Al cerrar, se reutiliza
    # únicamente el importe obtenido de ESA posición: nunca se rebalancea.
    slot_budget = capital * (1 - CASH_RESERVE) / MAX_POSITIONS
    reserve = capital * CASH_RESERVE
    available_slots = list(range(MAX_POSITIONS))
    slot_cash = {i: slot_budget for i in range(MAX_POSITIONS)}
    positions = {}  # ID -> ticker, shares, slot, entry_value
    ledger = {}
    hedge_ledger = {}
    active_hedges = {}
    realized_hedge_pnl = 0.0
    records = []
    warnings = []
    last_px = {}
    for date in sessions:
        row = prices.loc[date]
        for ticker, price in row.items():
            if pd.notna(price) and price > 0:
                last_px[ticker] = float(price)
        def price_of(ticker):
            return last_px.get(ticker, np.nan)

        # Ventas antes que compras para reutilizar el hueco liberado.
        for _, trade in longs[longs['Sesión salida'].eq(date)].iterrows():
            tid = int(trade['ID'])
            pos = positions.get(tid)
            if pos is None:
                continue
            p = price_of(pos['ticker'])
            if not np.isfinite(p):
                warnings.append(f'Sin precio de salida para {pos["ticker"]} el {date.date()}')
                continue
            proceeds = pos['shares'] * p
            slot_cash[pos['slot']] = proceeds
            available_slots.append(pos['slot'])
            ledger[tid].update({'Importe final/actual': proceeds, 'Ganancia / pérdida': proceeds - pos['entry_value'], 'Fecha ejecución salida': date})
            del positions[tid]

        buys = longs[longs['Sesión entrada'].eq(date)].sort_values('ID')
        for _, trade in buys.iterrows():
            if not available_slots:
                raise ValueError(f'Más de 8 posiciones simultáneas el {date:%d/%m/%Y}. Revisa las fechas del Excel.')
            p = price_of(trade['Ticker'])
            if not np.isfinite(p) or p <= 0:
                raise ValueError(f'Sin cotización de {trade["Ticker"]} en la compra del {date:%d/%m/%Y}.')
            slot = available_slots.pop(0)
            amount = slot_cash[slot]
            slot_cash[slot] = 0.0
            tid = int(trade['ID'])
            positions[tid] = {'ticker': trade['Ticker'], 'shares': amount / p, 'slot': slot, 'entry_value': amount}
            ledger[tid] = {'Importe inicial': amount, 'Precio entrada': p, 'Importe final/actual': amount,
                           'Ganancia / pérdida': 0.0, 'Fecha ejecución entrada': date, 'Fecha ejecución salida': pd.NaT}

        invested = 0.0
        for tid, pos in positions.items():
            p = price_of(pos['ticker'])
            if not np.isfinite(p):
                raise ValueError(f'Sin cotización para valorar {pos["ticker"]} el {date:%d/%m/%Y}.')
            value = pos['shares'] * p
            invested += value
            ledger[tid]['Importe final/actual'] = value
            ledger[tid]['Ganancia / pérdida'] = value - pos['entry_value']
        cash = reserve + sum(slot_cash.values())
        long_value = cash + invested

        # Los cortos se abren al 200% del valor de mercado LONG invertido.
        # Se mantienen las acciones y el cash; el P&L de los cortos se suma aparte.
        for _, trade in shorts[shorts['Sesión salida'].eq(date)].iterrows():
            tid = int(trade['ID'])
            if tid in active_hedges:
                h = active_hedges.pop(tid)
                p = price_of('QQQ')
                pnl = h['shares'] * (h['entry_price'] - p)
                realized_hedge_pnl += pnl
                hedge_ledger[tid].update({'Precio final/actual QQQ': p, 'Ganancia / pérdida': pnl, 'Fecha ejecución cierre': date})
        for _, trade in shorts[shorts['Sesión entrada'].eq(date)].iterrows():
            p = price_of('QQQ')
            if not np.isfinite(p) or p <= 0:
                raise ValueError(f'Sin precio QQQ para el short del {date:%d/%m/%Y}.')
            notional = hedge_multiplier * invested
            tid = int(trade['ID'])
            h = {'shares': notional / p, 'entry_price': p, 'notional': notional}
            active_hedges[tid] = h
            hedge_ledger[tid] = {'Valor invertido apertura': invested, 'Notional inicial': notional,
                                 'Precio entrada QQQ': p, 'Precio final/actual QQQ': p,
                                 'Ganancia / pérdida': 0.0, 'Fecha ejecución apertura': date,
                                 'Fecha ejecución cierre': pd.NaT}
        unrealized = 0.0
        for tid, h in active_hedges.items():
            p = price_of('QQQ')
            pnl = h['shares'] * (h['entry_price'] - p)
            unrealized += pnl
            hedge_ledger[tid].update({'Precio final/actual QQQ': p, 'Ganancia / pérdida': pnl})
        records.append({'Fecha': date, 'Cartera': long_value, 'Cartera + coberturas': long_value + realized_hedge_pnl + unrealized,
                        'Cash': cash, 'Invertido': invested, 'Posiciones': len(positions),
                        'P&L coberturas': realized_hedge_pnl + unrealized})
    equity = pd.DataFrame(records).set_index('Fecha')
    long_history = longs.copy().join(pd.DataFrame.from_dict(ledger, orient='index'), on='ID')
    hedge_history = shorts.copy().join(pd.DataFrame.from_dict(hedge_ledger, orient='index'), on='ID')
    return equity, long_history, hedge_history, warnings


def stats(s):
    if len(s) < 2 or s.iloc[0] <= 0:
        return np.nan, np.nan, np.nan, np.nan
    n = s / s.iloc[0]
    dd = n / n.cummax() - 1
    total_return = n.iloc[-1] - 1
    max_dd = dd.min()
    years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (n.iloc[-1] ** (1 / years) - 1) if years > 0 and n.iloc[-1] > 0 else np.nan
    cagr_dd = cagr / abs(max_dd) if max_dd < 0 and pd.notna(cagr) else np.nan
    return total_return, cagr, max_dd, cagr_dd


def style_fig(fig, title, height, is_money):
    fig.update_layout(height=height, margin=dict(l=30, r=15, t=85, b=35),
                      title=dict(text=title, x=.01, font=dict(color='#172033', size=18)),
                      paper_bgcolor='#fff', plot_bgcolor='#f8fafc', font=dict(color='#334155', size=13),
                      xaxis=dict(showgrid=False, linecolor='#94a3b8', automargin=True),
                      yaxis=dict(title='Valor ($)' if is_money else 'Drawdown (%)', gridcolor='#dbe3eb',
                                 automargin=True, tickprefix='$' if is_money else '', tickformat=',.0f' if is_money else '.1f',
                                 ticksuffix='' if is_money else '%'),
                      legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1), hovermode='x unified')


def result_color(v):
    if pd.isna(v): return 'color:#64748b'
    return 'color:#0a8f55;font-weight:800' if v > 0 else 'color:#d93025;font-weight:800' if v < 0 else 'font-weight:800'


today = pd.Timestamp(datetime.now(TZ).date())
st.title('Rentabilidad de la cartera')
a, m, b, c = st.columns([2.2, 1.8, 5, 1.4], vertical_alignment='bottom')
with a:
    capital = st.number_input('Capital inicial ($)', min_value=1_000.0, value=INITIAL_CAPITAL, step=10_000.0, format='%.0f')
with m:
    hedge_multiplier = st.number_input('Multiplicador cobertura QQQ', min_value=0.0, max_value=10.0, value=DEFAULT_HEDGE_MULTIPLIER, step=0.25, format='%.2f')
with b:
    year = st.radio('Periodo', ['Completo', 2022, 2023, 2024, 2025, 2026], index=0, horizontal=True)
period_label = '2022–2026' if year == 'Completo' else str(year)
with c:
    if st.button('↻ Actualizar', type='primary', use_container_width=True):
        st.cache_data.clear()
        st.rerun()
st.caption('8 posiciones máximo · 75% invertido inicialmente · 25% de reserva · sin rebalanceo · short QQQ ×multiplicador del valor invertido')

try:
    source = DEFAULT_FILE
    if not source.is_file():
        raise FileNotFoundError(f'No se encuentra {source.name} en la carpeta del proyecto: {source.parent}. Coloca el Excel junto a app.py.')
    st.caption(f'Excel utilizado: {source.name} · Última modificación: {datetime.fromtimestamp(source.stat().st_mtime, TZ):%d/%m/%Y %H:%M:%S}')
    trades = read_trades(source)
    current_hedges = trades[(trades['Tipo'] == 'short') & (trades['Salida'].ge(today)) & (trades['Entrada'].le(today))]
    if not current_hedges.empty:
        st.caption('Cobertura vigente en Excel: ' + '; '.join(f"{r.Entrada:%d/%m/%Y} a {r.Salida:%d/%m/%Y}" for r in current_hedges.itertuples(index=False)))
    tickers = tuple(sorted(set(trades['Ticker']) | set(BENCHMARKS.values())))
    start = min(trades['Entrada'].min(), pd.Timestamp('2022-01-01')) - pd.Timedelta(days=10)
    prices = get_prices(tickers, start.strftime('%Y-%m-%d'), (today + pd.Timedelta(days=2)).strftime('%Y-%m-%d'))
    missing = [t for t in tickers if t not in prices or prices[t].dropna().empty]
    if missing:
        raise ValueError('Faltan cotizaciones para: ' + ', '.join(missing) + '. No se omiten operaciones silenciosamente.')
    equity, long_history, hedge_history, warnings = backtest(trades, prices, capital, today, hedge_multiplier)
    all_eq = equity[['Cartera', 'Cartera + coberturas']].copy()
    for label, ticker in BENCHMARKS.items():
        s = prices[ticker].reindex(equity.index).ffill()
        first_price = s.iloc[0]
        all_eq[label] = s * capital / first_price if pd.notna(first_price) and first_price > 0 else np.nan
    view = all_eq.loc[((all_eq.index.year >= 2022) & (all_eq.index.year <= 2026) if year == 'Completo' else (all_eq.index.year == year)) & (all_eq.index <= today)].dropna()
    if view.empty:
        st.warning(f'No hay sesiones de cartera disponibles en {period_label}.')
        st.stop()
    if year == 'Completo' or year == today.year:
        st.caption(f'{period_label}: datos hasta {view.index[-1]:%d/%m/%Y}.')
    st.markdown('<div class="section">Evolución del patrimonio</div>', unsafe_allow_html=True)
    fig = go.Figure()
    for label in view.columns:
        fig.add_trace(go.Scatter(x=view.index, y=view[label], name=label, line=dict(color=COLORS[label], width=3 if label.startswith('Cartera') else 2.2),
                                 hovertemplate='%{x|%d/%m/%Y}<br><b>$%{y:,.0f}</b><extra>' + label + '</extra>'))
    style_fig(fig, f'Valor de la cartera · {period_label}', 560, True)
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False, 'responsive': True})
    st.markdown('<div class="section">Situación del periodo</div>', unsafe_allow_html=True)
    for label in ['Cartera', 'Cartera + coberturas']:
        x, y, z = st.columns(3)
        x.metric(f'Cantidad inicial · {label}', money(view[label].iloc[0]))
        y.metric(f'Cantidad final · {label}', money(view[label].iloc[-1]))
        z.metric(f'Ganancia / pérdida · {label}', money(view[label].iloc[-1] - view[label].iloc[0], True))
    for label in view.columns:
        st.markdown(f'<div class="section">{label}</div>', unsafe_allow_html=True)
        r, cagr, d, q = stats(view[label])
        if year == 'Completo':
            x, y, z, w = st.columns(4)
            x.metric('Rentabilidad acumulada', pct(r))
            y.metric('CAGR anualizado', pct(cagr))
            z.metric('Drawdown máximo', pct(d))
            w.metric('CAGR / Drawdown', ratio(q))
        else:
            x, y, z = st.columns(3)
            x.metric(f'Rentabilidad {period_label}', pct(r))
            y.metric('Drawdown máximo', pct(d))
            z.metric('Rentabilidad / drawdown', ratio(r / abs(d) if d < 0 else np.nan))
    dd = (view / view.cummax() - 1) * 100
    fig = go.Figure()
    for label in dd.columns:
        fig.add_trace(go.Scatter(x=dd.index, y=dd[label], name=label,
                                 line=dict(color=COLORS[label], width=2.8 if label.startswith('Cartera') else 2.1),
                                 fill='tozeroy' if label == 'Cartera + coberturas' else None,
                                 fillcolor='rgba(111,45,189,.12)' if label == 'Cartera + coberturas' else None,
                                 hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:.2f}%</b><extra>' + label + '</extra>'))
    fig.add_hline(y=0, line_width=1, line_color='#94a3b8')
    style_fig(fig, f'Curva de drawdown · {period_label}', 430, False)
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False, 'responsive': True})
    latest = equity.loc[view.index[-1]]
    st.markdown('<div class="section">Composición al cierre del periodo</div>', unsafe_allow_html=True)
    x, y, z, w = st.columns(4)
    x.metric('Inversión inicial (75%)', money(capital * 0.75))
    y.metric('Acciones invertidas actualmente', money(latest['Invertido']))
    z.metric('Cash (reserva inicial 25%)', money(latest['Cash']))
    w.metric('Posiciones abiertas', f"{int(latest['Posiciones'])}/{MAX_POSITIONS}")
    st.subheader(f'Histórico de operaciones Long · {period_label}')
    lh = (long_history.copy() if year == 'Completo' else long_history[(long_history['Entrada'].dt.year <= year) & (long_history['Salida'].isna() | (long_history['Salida'].dt.year >= year))].copy())
    lh['Estado'] = np.where(lh['Fecha ejecución salida'].notna(), '🔴 Cerrada', np.where(lh['Sesión entrada'].notna(), '🟢 Abierta', '⚪ Futura'))
    lh['Duración (días)'] = ((lh['Fecha ejecución salida'].fillna(today) - lh['Sesión entrada']).dt.days).clip(lower=0)
    lh['Rentabilidad'] = lh['Ganancia / pérdida'] / lh['Importe inicial']
    lh = lh[['Ticker', 'Entrada', 'Salida', 'Estado', 'Duración (días)', 'Importe inicial', 'Importe final/actual', 'Ganancia / pérdida', 'Rentabilidad']].sort_values('Entrada', ascending=False)
    for col in ['Entrada', 'Salida']:
        lh[col] = lh[col].dt.strftime('%d/%m/%Y').fillna('-')
    st.dataframe(lh.style.map(result_color, subset=['Ganancia / pérdida', 'Rentabilidad']).format({
        'Importe inicial': money, 'Importe final/actual': money,
        'Ganancia / pérdida': lambda v: money(v, True), 'Rentabilidad': pct,
        'Duración (días)': lambda v: '-' if pd.isna(v) else f'{int(v)} días'}), use_container_width=True, hide_index=True)
    st.subheader(f'Histórico de coberturas Short QQQ · {period_label}')
    hh = (hedge_history.copy() if year == 'Completo' else hedge_history[(hedge_history['Entrada'].dt.year <= year) & (hedge_history['Salida'].isna() | (hedge_history['Salida'].dt.year >= year))].copy())
    hh['Estado'] = np.where(hh['Fecha ejecución cierre'].notna(), '🔴 Cerrada', np.where(hh['Sesión entrada'].notna(), '🟢 Abierta', '⚪ Futura'))
    hh['Rentabilidad'] = hh['Ganancia / pérdida'] / hh['Notional inicial'].replace(0, np.nan)
    hh = hh[['Ticker', 'Entrada', 'Salida', 'Estado', 'Valor invertido apertura', 'Notional inicial', 'Precio entrada QQQ', 'Precio final/actual QQQ', 'Ganancia / pérdida', 'Rentabilidad']].sort_values('Entrada', ascending=False)
    for col in ['Entrada', 'Salida']:
        hh[col] = hh[col].dt.strftime('%d/%m/%Y').fillna('-')
    st.dataframe(hh.style.map(result_color, subset=['Ganancia / pérdida', 'Rentabilidad']).format({
        'Valor invertido apertura': money, 'Notional inicial': money,
        'Precio entrada QQQ': lambda v: 'N/D' if pd.isna(v) else f'${v:,.2f}',
        'Precio final/actual QQQ': lambda v: 'N/D' if pd.isna(v) else f'${v:,.2f}',
        'Ganancia / pérdida': lambda v: money(v, True), 'Rentabilidad': pct}), use_container_width=True, hide_index=True)
    if warnings:
        st.warning('\n'.join(sorted(set(warnings))))
    st.caption('Backtest continuo desde la primera operación disponible; el selector muestra años naturales sin reiniciar capital. '
               'El 25% es la reserva inicial, no un porcentaje fijo diario. Cada posición utiliza un hueco de 8 y sus propios ingresos de venta para la siguiente compra. '
               'Las coberturas QQQ se dimensionan al abrir al multiplicador seleccionado del valor de mercado invertido en acciones, sin redimensionarlas. '
               'Precios ajustados de Yahoo Finance; ejecución al cierre de la primera sesión igual o posterior a la fecha indicada. '
               'Sin costes, intereses, comisiones de préstamo, slippage, impuestos ni margen exigido. '
               'Las fechas futuras del Excel no se ejecutan hasta que llegue su sesión.')
except Exception as exc:
    st.error(f'No se ha podido generar el dashboard: {exc}')
    st.exception(exc)
