-- ============================================================================
-- QUIK Exporter v3 — единый список инструментов, буферизация, авто-выгрузки
-- ============================================================================
local CLASS_FUT = "SPBFUT"
local DATA_DIR  = "d:\\DSProjects\\sber-futures-analytics\\data\\"
local LOG_FILE  = DATA_DIR .. "quik_exporter.log"
-- ЕДИНСТВЕННОЕ МЕСТО ДЛЯ РЕДАКТИРОВАНИЯ ИНСТРУМЕНТОВ.
-- Чтобы добавить инструмент, допиши строку в этот список.
-- ticker  — код контракта в QUIK.
-- history — выгружать ли исторические пятиминутки (true/false).
-- daily   — выгружать ли дневные свечи (true/false).
local INSTRUMENTS = {
    { ticker = "RIU6",  history = true,  daily = true  },
    { ticker = "BRQ6",  history = true,  daily = false },
    { ticker = "SiU6",  history = true,  daily = false },
    { ticker = "SRU6",  history = true,  daily = true  },
}
-- Настройки батчинга
local FLUSH_INTERVAL_MS = 500
local FLUSH_BATCH_SIZE  = 100
-- Из списка инструментов автоматически строим множество отслеживаемых тикеров.
local TRACKED = {}
for _, inst in ipairs(INSTRUMENTS) do
    TRACKED[inst.ticker] = true
end
local is_running = true
-- Буферы по тикерам создаются автоматически по TRACKED.
local buffers = {}
for tk, _ in pairs(TRACKED) do
    buffers[tk] = { lines = {}, last_flush_ms = 0 }
end
-- Счётчики для диагностики
local stats = { received = 0, written = 0, dropped = 0, last_log = 0 }
-- ---------- УТИЛИТЫ --------------------------------------------------------
local function log_msg(msg)
    local f = io.open(LOG_FILE, "a")
    if f then
        f:write(os.date("%Y-%m-%d %H:%M:%S") .. " " .. msg .. "\n")
        f:close()
    end
end
local function today_str()
    return os.date("%Y-%m-%d")
end
local function current_ms()
    return os.time() * 1000
end
-- ---------- СБРОС БУФЕРА НА ДИСК -------------------------------------------
local function flush_buffer(ticker)
    local buf = buffers[ticker]
    if not buf or #buf.lines == 0 then return end
    local path = DATA_DIR .. "allTrades_" .. ticker .. "_" .. today_str() .. ".jsonl"
    local f = io.open(path, "a")
    if not f then
        stats.dropped = stats.dropped + #buf.lines
        log_msg("ERROR: не удалось открыть " .. path .. ", потеряно " .. #buf.lines)
        buf.lines = {}
        return
    end
    f:write(table.concat(buf.lines, "\n") .. "\n")
    f:close()
    stats.written = stats.written + #buf.lines
    buf.lines = {}
    buf.last_flush_ms = current_ms()
end
local function flush_all_buffers()
    for tk, _ in pairs(TRACKED) do
        flush_buffer(tk)
    end
end
-- ---------- ОПРЕДЕЛЕНИЕ СТОРОНЫ --------------------------------------------
local function detect_side(flags)
    if bit and bit.band then
        if bit.band(flags, 0x1) ~= 0 then return "Sell" end
        return "Buy"
    else
        if flags % 2 == 1 then return "Sell" end
        return "Buy"
    end
end
-- ---------- OnAllTrade — приём обезличенных сделок -------------------------
function OnAllTrade(trade)
    if not is_running then return end
    if trade.class_code ~= CLASS_FUT then return end
    if not TRACKED[trade.sec_code] then return end
    local dt = trade.datetime
    local ts_sec = os.time({
        year = dt.year, month = dt.month, day = dt.day,
        hour = dt.hour, min = dt.min, sec = dt.sec
    })
    local timestamp_ms = ts_sec * 1000 + (dt.ms or 0)
    local line = string.format(
        '{"timestamp":%d,"ticker":"%s","price":%s,"volume":%s,"side":"%s","trade_id":%s}',
        timestamp_ms, trade.sec_code, tostring(trade.price), tostring(trade.qty),
        detect_side(trade.flags), tostring(trade.trade_num)
    )
    local buf = buffers[trade.sec_code]
    table.insert(buf.lines, line)
    stats.received = stats.received + 1
    if #buf.lines >= FLUSH_BATCH_SIZE then
        flush_buffer(trade.sec_code)
    end
end
-- ---------- ИСТОРИЧЕСКАЯ ВЫГРУЗКА СВЕЧЕЙ -----------------------------------
local function safe_write_simple(path, line)
    local f = io.open(path, "a")
    if f then
        f:write(line .. "\n")
        f:close()
        return true
    end
    return false
end
local function to_json_flat(t)
    local parts = {}
    for k, v in pairs(t) do
        local val
        if type(v) == "string" then val = '"' .. v .. '"'
        elseif type(v) == "number" then val = tostring(v)
        elseif type(v) == "boolean" then val = v and "true" or "false"
        else val = "null" end
        table.insert(parts, '"' .. k .. '":' .. val)
    end
    return "{" .. table.concat(parts, ",") .. "}"
end
local function export_historical_candles(ticker)
    local ds, is_error = CreateDataSource(CLASS_FUT, ticker, INTERVAL_M5)
    if is_error or not ds then
        log_msg("ERROR: CreateDataSource не удалось для " .. ticker)
        return
    end
    local t0 = os.time()
    while os.time() - t0 < 10 and ds:Size() == 0 do end
    local n = ds:Size()
    if n == 0 then
        log_msg("WARN: пустой DataSource для " .. ticker)
        ds:Close()
        return
    end
    local path = DATA_DIR .. "historical_candles_" .. ticker .. "_" .. today_str() .. ".jsonl"
    local today = os.date("*t")
    local session_start = os.time({
        year = today.year, month = today.month, day = today.day,
        hour = 9, min = 0, sec = 0
    })
    local count = 0
    for i = 1, n do
        local t = ds:T(i)
        if t then
            local candle_ts = os.time({
                year = t.year, month = t.month, day = t.day,
                hour = t.hour, min = t.min, sec = t.sec
            })
            if candle_ts >= session_start then
                local rec = {
                    timestamp = candle_ts * 1000, ticker = ticker,
                    open = ds:O(i), high = ds:H(i), low = ds:L(i),
                    close = ds:C(i), volume = ds:V(i)
                }
                safe_write_simple(path, to_json_flat(rec))
                count = count + 1
            end
        end
    end
    ds:Close()
    log_msg("Выгружено " .. count .. " свечей по " .. ticker)
end
-- Дневная выгрузка теперь работает по любому переданному тикеру.
local function export_daily_candles(ticker)
    local ds, is_error = CreateDataSource(CLASS_FUT, ticker, INTERVAL_D1)
    if is_error or not ds then
        log_msg("ERROR: дневные свечи не получены для " .. ticker)
        return
    end
    local t0 = os.time()
    while os.time() - t0 < 10 and ds:Size() == 0 do end
    local n = ds:Size()
    if n == 0 then ds:Close() return end
    local path = DATA_DIR .. "daily_candles_" .. ticker .. ".jsonl"
    local f = io.open(path, "w")
    if f then f:close() end
    local from_idx = math.max(1, n - 9)
    for i = from_idx, n do
        local t = ds:T(i)
        if t then
            local ts = os.time({
                year = t.year, month = t.month, day = t.day,
                hour = 0, min = 0, sec = 0
            })
            local rec = {
                timestamp = ts * 1000, ticker = ticker,
                open = ds:O(i), high = ds:H(i), low = ds:L(i),
                close = ds:C(i), volume = ds:V(i)
            }
            safe_write_simple(path, to_json_flat(rec))
        end
    end
    ds:Close()
    log_msg("Дневные свечи выгружены для " .. ticker)
end
-- Выгрузка всех дневных свечей по флагу daily из списка инструментов.
local function export_all_daily()
    for _, inst in ipairs(INSTRUMENTS) do
        if inst.daily then
            export_daily_candles(inst.ticker)
        end
    end
end
-- Выгрузка всех исторических пятиминуток по флагу history из списка.
local function export_all_historical()
    for _, inst in ipairs(INSTRUMENTS) do
        if inst.history then
            export_historical_candles(inst.ticker)
        end
    end
end
local function check_history_request()
    local flag_path = DATA_DIR .. "request_history.flag"
    local f = io.open(flag_path, "r")
    if not f then return end
    f:close()
    log_msg("Получен запрос на историческую выгрузку")
    export_all_historical()
    export_all_daily()
    local done_path = DATA_DIR .. "history_loaded_" .. today_str() .. ".flag"
    local fd = io.open(done_path, "w")
    if fd then fd:write("ok\n") fd:close() end
    os.remove(flag_path)
    log_msg("Историческая выгрузка завершена")
end
-- ---------- ГЛАВНЫЙ ЦИКЛ ---------------------------------------------------
function main()
    log_msg("=== quik_exporter v3 запущен (единый список инструментов) ===")
    export_all_daily()
    local last_daily_update = os.date("*t").day
    while is_running do
        check_history_request()
        flush_all_buffers()
        local now_ms = current_ms()
        if now_ms - stats.last_log >= 60000 then
            log_msg(string.format(
                "STATS: получено=%d, записано=%d, потеряно=%d",
                stats.received, stats.written, stats.dropped
            ))
            stats.last_log = now_ms
        end
        local now = os.date("*t")
        if now.day ~= last_daily_update and now.hour >= 9 and now.min >= 50 then
            export_all_daily()
            last_daily_update = now.day
        end
        if sleep then sleep(500) else
            local t = os.time()
            while os.time() - t < 1 do end
        end
    end
    flush_all_buffers()
    log_msg(string.format(
        "FINAL STATS: получено=%d, записано=%d, потеряно=%d",
        stats.received, stats.written, stats.dropped
    ))
    log_msg("=== quik_exporter остановлен ===")
end
function OnStop()
    is_running = false
    flush_all_buffers()
    return 5000
end
