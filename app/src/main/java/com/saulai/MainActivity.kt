package com.saulai

import android.content.Context
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

fun http(method: String, url: String, body: String? = null, headers: Map<String, String> = emptyMap()): String {
    val c = URL(url).openConnection() as HttpURLConnection
    c.requestMethod = method
    c.connectTimeout = 15000
    c.readTimeout = 300000
    headers.forEach { (k, v) -> c.setRequestProperty(k, v) }
    if (body != null) {
        c.doOutput = true
        c.setRequestProperty("Content-Type", "application/json")
        c.outputStream.use { it.write(body.toByteArray()) }
    }
    val code = c.responseCode
    val text = (if (code < 400) c.inputStream else c.errorStream).bufferedReader().readText()
    if (code >= 400) throw Exception("HTTP $code: ${text.take(200)}")
    return text
}

fun fetchRepo(repo: String, token: String): JSONObject {
    val h = mutableMapOf("Accept" to "application/vnd.github+json")
    if (token.isNotBlank()) h["Authorization"] = "Bearer $token"
    val info = JSONObject(http("GET", "https://api.github.com/repos/$repo", null, h))
    val branch = info.getString("default_branch")
    val sha = JSONObject(http("GET", "https://api.github.com/repos/$repo/commits/$branch", null, h)).getString("sha").take(7)
    val cfg = JSONObject(http("GET", "https://raw.githubusercontent.com/$repo/$branch/app_config.json", null, h))
    return cfg.put("sha", sha)
}

class Mcp(private val base: String, private val token: String) {
    private var id = 0
    private fun rpc(method: String, params: JSONObject = JSONObject()): JSONObject {
        val req = JSONObject().put("jsonrpc", "2.0").put("id", ++id).put("method", method).put("params", params)
        val h = if (token.isNotBlank()) mapOf("Authorization" to "Bearer $token") else emptyMap()
        val r = JSONObject(http("POST", base.trimEnd('/') + "/mcp", req.toString(), h))
        if (r.has("error")) throw Exception(r.getJSONObject("error").optString("message"))
        return r.getJSONObject("result")
    }
    fun connect(): List<String> {
        rpc("initialize", JSONObject().put("protocolVersion", "2025-03-26").put("capabilities", JSONObject())
            .put("clientInfo", JSONObject().put("name", "SaulAI").put("version", "1.0")))
        val t = rpc("tools/list").getJSONArray("tools")
        return List(t.length()) { t.getJSONObject(it).getString("name") }
    }
    fun chat(history: JSONArray): String {
        val r = rpc("tools/call", JSONObject().put("name", "chat").put("arguments", JSONObject().put("messages", history)))
        return r.getJSONArray("content").getJSONObject(0).getString("text")
    }
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                Surface(Modifier.fillMaxSize()) { App(this) }
            }
        }
    }
}

@Composable
fun Field(label: String, v: String, secret: Boolean = false, on: (String) -> Unit) {
    OutlinedTextField(
        value = v, onValueChange = on, modifier = Modifier.fillMaxWidth(),
        label = { Text(label) }, singleLine = true,
        visualTransformation = if (secret) PasswordVisualTransformation() else VisualTransformation.None
    )
}

@Composable
fun App(ctx: Context) {
    val sp = remember { ctx.getSharedPreferences("s", 0) }
    var repo by remember { mutableStateOf(sp.getString("repo", "mertcakh2-cmd/saul-ai")!!) }
    var ghTok by remember { mutableStateOf(sp.getString("ght", "")!!) }
    var server by remember { mutableStateOf(sp.getString("server", "http://127.0.0.1:8080")!!) }
    var mcpTok by remember { mutableStateOf(sp.getString("mcpt", "")!!) }
    var sys by remember { mutableStateOf(sp.getString("sys", "")!!) }
    var title by remember { mutableStateOf(sp.getString("title", "Saul AI")!!) }
    var status by remember { mutableStateOf("Not synced") }
    var showSet by remember { mutableStateOf(false) }
    var input by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    val msgs = remember { mutableStateListOf<Pair<String, String>>() }
    val scope = rememberCoroutineScope()
    val list = rememberLazyListState()
    fun put(k: String, v: String) = sp.edit().putString(k, v).apply()

    fun sync() {
        scope.launch {
            status = "Syncing…"
            var gh = ""
            try {
                val cfg = withContext(Dispatchers.IO) { fetchRepo(repo, ghTok) }
                title = cfg.optString("name", title); sys = cfg.optString("system_prompt", sys)
                put("title", title); put("sys", sys)
                if (!sp.contains("server") && cfg.optString("server_url").isNotBlank()) server = cfg.optString("server_url")
                gh = "✓ $repo@${cfg.optString("sha")}"
            } catch (e: Exception) { gh = "⚠ GitHub: ${e.message}" }
            val mcp = try {
                val tools = withContext(Dispatchers.IO) { Mcp(server, mcpTok).connect() }
                "✓ MCP: ${tools.joinToString()}"
            } catch (e: Exception) { "⚠ MCP: ${e.message}" }
            status = "$gh\n$mcp"
        }
    }

    fun send() {
        val t = input.trim()
        if (t.isEmpty() || busy) return
        input = ""; msgs.add("user" to t); busy = true
        scope.launch {
            try {
                val hist = JSONArray()
                if (sys.isNotBlank()) hist.put(JSONObject().put("role", "system").put("content", sys))
                msgs.forEach { hist.put(JSONObject().put("role", it.first).put("content", it.second)) }
                val r = withContext(Dispatchers.IO) { Mcp(server, mcpTok).chat(hist) }
                msgs.add("assistant" to r)
            } catch (e: Exception) { msgs.add("assistant" to "⚠ ${e.message}") }
            busy = false
            list.animateScrollToItem(msgs.lastIndex)
        }
    }

    LaunchedEffect(Unit) { sync() }

    Column(Modifier.fillMaxSize().padding(12.dp)) {
        Row(Modifier.fillMaxWidth()) {
            Text(title, style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
            TextButton(onClick = { sync() }) { Text("Sync") }
            TextButton(onClick = { showSet = !showSet }) { Text("Settings") }
        }
        Text(status, style = MaterialTheme.typography.bodySmall)
        if (showSet) {
            Column(Modifier.verticalScroll(rememberScrollState()).heightIn(max = 320.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Field("GitHub repo (owner/name)", repo) { repo = it; put("repo", it) }
                Field("GitHub token (private repos)", ghTok, true) { ghTok = it; put("ght", it) }
                Field("MCP server URL", server) { server = it; put("server", it) }
                Field("MCP token (optional)", mcpTok, true) { mcpTok = it; put("mcpt", it) }
            }
        }
        LazyColumn(Modifier.weight(1f).fillMaxWidth(), state = list) {
            items(msgs) { (role, text) ->
                Row(
                    Modifier.fillMaxWidth().padding(vertical = 4.dp),
                    horizontalArrangement = if (role == "user") Arrangement.End else Arrangement.Start
                ) {
                    Box(
                        Modifier.widthIn(max = 300.dp)
                            .background(
                                if (role == "user") MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant,
                                RoundedCornerShape(16.dp)
                            ).padding(12.dp)
                    ) { Text(text) }
                }
            }
        }
        if (busy) Text("thinking…", style = MaterialTheme.typography.bodySmall)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(
                value = input, onValueChange = { input = it }, modifier = Modifier.weight(1f),
                placeholder = { Text("Message") }, maxLines = 4
            )
            Button(onClick = { send() }) { Text("Send") }
        }
    }
}
