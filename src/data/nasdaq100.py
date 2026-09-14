"""Tickers que pertenecieron al Nasdaq-100 en algún momento entre 2015 y 2023.

Lista estática compilada el 2026-09-13 a partir de los anuncios anuales de
reconstitución del índice (Nasdaq, diciembre de cada año) y de los cambios
intermedios publicados. No se modela la membresía por fecha (Sección 6.1 de la
spec): un ticker que entró en 2021 se admite también en 2016. Incluye
tickers ya retirados (adquisiciones, cambios de nombre) porque FNSPID los
etiqueta con el símbolo vigente en la fecha de la noticia.
"""
from __future__ import annotations

NASDAQ100_TICKERS: frozenset[str] = frozenset({
    # Mega y large caps núcleo
    "AAPL", "MSFT", "AMZN", "NVDA", "META", "FB", "GOOGL", "GOOG", "TSLA", "AVGO", "COST", "NFLX",
    "ADBE", "PEP", "CSCO", "AMD", "TMUS", "CMCSA", "INTC", "INTU", "TXN", "QCOM", "AMGN", "HON",
    "AMAT", "BKNG", "PCLN", "ISRG", "SBUX", "ADP", "MDLZ", "GILD", "VRTX", "ADI", "REGN", "LRCX",
    "PANW", "MU", "PYPL", "SNPS", "CDNS", "KLAC", "MELI", "CSX", "MAR", "ORLY", "ASML", "CTAS",
    "MNST", "NXPI", "ABNB", "PCAR", "FTNT", "CHTR", "WDAY", "ADSK", "ROST", "MRVL", "PAYX", "ODFL",
    "CPRT", "DXCM", "KDP", "AEP", "MRNA", "EXC", "IDXX", "LULU", "KHC", "CTSH", "EA", "VRSK",
    "CSGP", "BIIB", "FAST", "GEHC", "XEL", "ON", "BKR", "CCEP", "ZS", "ANSS", "TTD", "DDOG",
    "TEAM", "ILMN", "WBD", "GFS", "ALGN", "ENPH", "FANG", "DLTR", "WBA", "SIRI", "CDW", "MDB",
    "CRWD", "TTWO", "MCHP", "CEG", "DASH", "SPLK", "ROP", "LIN", "AZN", "ATVI", "EBAY",
    # Miembros retirados o renombrados entre 2015 y 2023
    "JD", "PDD", "BIDU", "NTES", "ZM", "DOCU", "OKTA", "PTON", "SGEN", "MTCH", "CERN", "CHKP",
    "FISV", "FOXA", "FOX", "INCY", "LBTYA", "LBTYK", "CTXS", "XLNX", "MXIM", "SWKS", "TCOM",
    "CTRP", "VOD", "EXPE", "ULTA", "WYNN", "HSIC", "TRIP", "VIAB", "VIAC", "DISH", "JBHT", "QRVO",
    "NCLH", "AAL", "MYL", "WDC", "STX", "SYMC", "NLOK", "ADS", "AKAM", "YHOO", "SNDK", "TSCO",
    "MAT", "HAS", "BMRN", "GRMN", "CA", "ESRX", "XRAY", "VRSN", "NTAP", "LILA", "LILAK", "LVNTA",
    "QVCA", "DISCA", "DISCK", "ALXN", "CELG", "SHPG", "EXPD", "HOLX", "WLTW", "UAL", "SBAC",
    "RIVN", "LCID", "CHRW", "KLAC", "ADS", "BBBY", "SPLK", "CDW", "NXPI", "TMUS", "MDLZ", "CTAS",
})
