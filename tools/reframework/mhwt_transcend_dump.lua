-- MH_Wilds_tools: dump armor rarity and slots, and the slots of the armor you own as the game
-- computes them, transcended (SpUpgrade) or not. Source of the rule in scraper.transcended_slots.
-- Install: copy to <game>/reframework/autorun/. Output: <game>/reframework/data/mhwt_transcend_dump.json
-- Runs once when the save is loaded; re-run from the REFramework menu. Only reads the save.

local OUT = "mhwt_transcend_dump.json"
local done = false
local status = "not run"

local function try(f, ...)
    local ok, r = pcall(f, ...)
    if ok then return r end
    return nil
end

local function val(x)
    if x == nil then return nil end
    if type(x) ~= "userdata" then return x end
    local v = try(function() return x:get_field("_Value") end)
    if v ~= nil then return v end
    return try(function() return x.value__ end) or tostring(x)
end

-- Iterate a managed array or List<T>
local function each(coll)
    local items = {}
    if coll == nil then return items end
    local n = try(function() return coll:get_size() end)
    if n then
        for i = 0, n - 1 do items[#items + 1] = coll:get_element(i) end
        return items
    end
    n = try(function() return coll:call("get_Count") end)
    if n then
        for i = 0, n - 1 do items[#items + 1] = coll:call("get_Item", i) end
    end
    return items
end

local msg_get = nil
local function text(guid, lang)
    if msg_get == nil then
        local t = sdk.find_type_definition("via.gui.message")
        msg_get = t and t:get_method("get(System.Guid, via.Language)") or false
    end
    if not msg_get then return nil end
    return try(function() return msg_get:call(nil, guid, lang) end)
end

local function list_of(arr)
    local out = {}
    for _, s in ipairs(each(arr)) do out[#out + 1] = val(s) end
    return out
end

local function method(tn, sig)
    local t = sdk.find_type_definition(tn)
    return t and t:get_method(sig)
end

local function slots(w)
    local m = method("app.ArmorUtil", "getSlotLevelArray(app.savedata.cEquipWork)")
    return list_of(m:call(nil, w))
end

local function equip_box()
    local sm = sdk.get_managed_singleton("app.SaveDataManager")
    local sd = sm and try(function() return sm:call("getCurrentUserSaveData") end)
    return sd and try(function() return sd._Equip._EquipBox end)
end

local function owned_armor()
    local get_data = method("app.ArmorUtil", "getArmorData(app.savedata.cEquipWork)")
    local owned = {}
    for _, w in ipairs(each(equip_box())) do
        local cd = w:call("get_Category") == 0 and get_data:call(nil, w) -- 0 = armor
        if cd then
            owned[#owned + 1] = {
                name_en = text(cd._Name, 1), base_slots = list_of(cd._SlotLevel),
                transcended = w:call("isSpUpgrade"), slots = slots(w),
            }
        end
    end
    return owned
end

local function dump()
    local mgr = sdk.get_managed_singleton("app.VariousDataManager")
    local eq = mgr and try(function() return mgr._Setting._EquipDatas end)
    if not eq then status = "VariousDataManager not ready"; return false end
    if not equip_box() then status = "save not loaded yet"; return false end

    local rare_by_series, series_rows = {}, {}
    for _, s in ipairs(each(eq._ArmorSeriesData._Values)) do
        local k, r = val(s._Series), val(s._Rare)
        rare_by_series[tostring(k)] = r
        series_rows[#series_rows + 1] = { series = k, rare = r, name_en = text(s._Name, 1), name_fr = text(s._Name, 2) }
    end

    local armors = {}
    for _, a in ipairs(each(eq._ArmorData._Values)) do
        local series = val(a._Series)
        local row = {
            index = val(a._Index), series = series, part = val(a._PartsType),
            rare = rare_by_series[tostring(series)], slots = list_of(a._SlotLevel),
            name_en = text(a._Name, 1), name_fr = text(a._Name, 2),
        }
        armors[#armors + 1] = row
    end

    json.dump_file(OUT, { armors = armors, series = series_rows, owned = owned_armor() })
    status = ("dumped %d armors to reframework/data/%s"):format(#armors, OUT)
    return true
end

re.on_frame(function()
    if done then return end
    local ok, r = pcall(dump)
    if not ok then status = "error: " .. tostring(r); done = true
    elseif r then done = true end
end)

re.on_draw_ui(function()
    if imgui.tree_node("MHWT transcend dump") then
        imgui.text(status)
        if imgui.button("Run again") then
            local ok, r = pcall(dump)
            if not ok then status = "error: " .. tostring(r) end
        end
        imgui.tree_pop()
    end
end)
