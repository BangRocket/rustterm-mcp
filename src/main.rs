use chrono::{DateTime, Local};
use rmcp::{
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::*,
    tool, tool_handler, tool_router,
    transport::stdio,
    ErrorData as McpError, ServerHandler, ServiceExt,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::process::Command;
use tokio::sync::Mutex;
use tracing::info;

const MAX_HISTORY_SIZE: usize = 50;
const MAX_FILE_SIZE: u64 = 10 * 1024 * 1024; // 10 MB
const DANGEROUS_COMMANDS: &[&str] = &["rm -rf /", "rm -rf /*", "mkfs", ":(){:|:&};:"];

// ============================================================================
// Request/Response Types
// ============================================================================

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ExecuteCommandRequest {
    /// The command to execute
    pub command: String,
    /// Timeout in seconds (default: 30)
    #[serde(default = "default_timeout")]
    pub timeout: u64,
}

fn default_timeout() -> u64 {
    30
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct GetCommandHistoryRequest {
    /// Number of history entries to retrieve (default: 10, max: 50)
    #[serde(default = "default_history_count")]
    pub count: usize,
}

fn default_history_count() -> usize {
    10
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ChangeDirectoryRequest {
    /// The path to change to
    pub path: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ListDirectoryRequest {
    /// The path to list (defaults to current directory)
    pub path: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ReadFileRequest {
    /// Path to the file to read
    pub path: String,
    /// Starting row (0-based, optional)
    pub start_row: Option<usize>,
    /// Ending row (0-based, inclusive, optional)
    pub end_row: Option<usize>,
    /// Parse content as JSON and pretty-print
    #[serde(default)]
    pub as_json: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct WriteFileRequest {
    /// Path to the file to write
    pub path: String,
    /// Content to write
    pub content: String,
    /// Write mode: "overwrite" or "append" (default: "overwrite")
    #[serde(default = "default_write_mode")]
    pub mode: String,
}

fn default_write_mode() -> String {
    "overwrite".to_string()
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct InsertFileContentRequest {
    /// Path to the file
    pub path: String,
    /// Content to insert
    pub content: String,
    /// Single row number to insert at (0-based)
    pub row: Option<usize>,
    /// Multiple row numbers to insert at (0-based)
    pub rows: Option<Vec<usize>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DeleteFileContentRequest {
    /// Path to the file
    pub path: String,
    /// Single row number to delete (0-based)
    pub row: Option<usize>,
    /// Multiple row numbers to delete (0-based)
    pub rows: Option<Vec<usize>>,
    /// Substring to delete within the specified rows
    pub substring: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct UpdateFileContentRequest {
    /// Path to the file
    pub path: String,
    /// New content to replace with
    pub content: String,
    /// Single row number to update (0-based)
    pub row: Option<usize>,
    /// Multiple row numbers to update (0-based)
    pub rows: Option<Vec<usize>>,
    /// Substring to replace within the specified rows
    pub substring: Option<String>,
}

// ============================================================================
// Command History Entry
// ============================================================================

#[derive(Debug, Clone, Serialize)]
pub struct CommandHistoryEntry {
    pub timestamp: DateTime<Local>,
    pub command: String,
    pub success: bool,
    pub return_code: Option<i32>,
    pub duration_ms: u128,
}

// ============================================================================
// RustTerm MCP Server
// ============================================================================

#[derive(Clone)]
pub struct RustTermServer {
    current_dir: Arc<Mutex<PathBuf>>,
    command_history: Arc<Mutex<VecDeque<CommandHistoryEntry>>>,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl RustTermServer {
    pub fn new() -> Self {
        let current_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
        Self {
            current_dir: Arc::new(Mutex::new(current_dir)),
            command_history: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_HISTORY_SIZE))),
            tool_router: Self::tool_router(),
        }
    }

    /// Check if a command is potentially dangerous
    fn is_dangerous_command(command: &str) -> bool {
        let normalized = command.to_lowercase();
        DANGEROUS_COMMANDS.iter().any(|&dangerous| normalized.contains(dangerous))
    }

    /// Add an entry to command history
    async fn add_to_history(&self, entry: CommandHistoryEntry) {
        let mut history = self.command_history.lock().await;
        if history.len() >= MAX_HISTORY_SIZE {
            history.pop_front();
        }
        history.push_back(entry);
    }

    // ========================================================================
    // Command Execution Tools
    // ========================================================================

    #[tool(description = "Execute a terminal command with optional timeout. Returns stdout, stderr, return code, and execution duration.")]
    async fn execute_command(
        &self,
        Parameters(req): Parameters<ExecuteCommandRequest>,
    ) -> Result<CallToolResult, McpError> {
        // Security check
        if Self::is_dangerous_command(&req.command) {
            return Ok(CallToolResult::error(vec![ContentBlock::text(
                "Error: This command has been blocked for safety reasons.",
            )]));
        }

        let start = Instant::now();
        let current_dir = self.current_dir.lock().await.clone();

        // Determine shell based on platform
        let (shell, shell_arg) = if cfg!(target_os = "windows") {
            ("cmd", "/C")
        } else {
            ("/bin/bash", "-c")
        };

        let result = tokio::time::timeout(
            std::time::Duration::from_secs(req.timeout),
            Command::new(shell)
                .arg(shell_arg)
                .arg(&req.command)
                .current_dir(&current_dir)
                // The server's own stdin is the JSON-RPC transport. A child that
                // inherits it and reads stdin swallows every request sent after
                // it, silencing the server until the child exits.
                .stdin(std::process::Stdio::null())
                .output(),
        )
        .await;

        let duration = start.elapsed();
        let duration_ms = duration.as_millis();

        match result {
            Ok(Ok(output)) => {
                let stdout = String::from_utf8_lossy(&output.stdout).to_string();
                let stderr = String::from_utf8_lossy(&output.stderr).to_string();
                let return_code = output.status.code();
                let success = output.status.success();

                // Add to history
                self.add_to_history(CommandHistoryEntry {
                    timestamp: Local::now(),
                    command: req.command.clone(),
                    success,
                    return_code,
                    duration_ms,
                })
                .await;

                let response = format!(
                    "Command: {}\n\
                     Status: {}\n\
                     Return Code: {}\n\
                     Duration: {:.2}s\n\n\
                     --- STDOUT ---\n{}\n\
                     --- STDERR ---\n{}",
                    req.command,
                    if success { "Success" } else { "Failed" },
                    return_code.map_or("N/A".to_string(), |c| c.to_string()),
                    duration.as_secs_f64(),
                    if stdout.is_empty() { "(empty)" } else { &stdout },
                    if stderr.is_empty() { "(empty)" } else { &stderr },
                );

                if success {
                    Ok(CallToolResult::success(vec![ContentBlock::text(response)]))
                } else {
                    Ok(CallToolResult::error(vec![ContentBlock::text(response)]))
                }
            }
            Ok(Err(e)) => {
                self.add_to_history(CommandHistoryEntry {
                    timestamp: Local::now(),
                    command: req.command.clone(),
                    success: false,
                    return_code: None,
                    duration_ms,
                })
                .await;

                Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                    "Failed to execute command: {}",
                    e
                ))]))
            }
            Err(_) => {
                self.add_to_history(CommandHistoryEntry {
                    timestamp: Local::now(),
                    command: req.command.clone(),
                    success: false,
                    return_code: None,
                    duration_ms,
                })
                .await;

                Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                    "Command timed out after {} seconds",
                    req.timeout
                ))]))
            }
        }
    }

    #[tool(description = "Get recent command execution history with timestamps, commands, and success status.")]
    async fn get_command_history(
        &self,
        Parameters(req): Parameters<GetCommandHistoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        let count = req.count.min(MAX_HISTORY_SIZE);
        let history = self.command_history.lock().await;

        if history.is_empty() {
            return Ok(CallToolResult::success(vec![ContentBlock::text(
                "No command history available.",
            )]));
        }

        let entries: Vec<_> = history.iter().rev().take(count).collect();
        let mut output = String::from("Command History:\n");
        output.push_str(&"=".repeat(60));
        output.push('\n');

        for (i, entry) in entries.iter().enumerate() {
            output.push_str(&format!(
                "{}. [{}] {}\n   Status: {} | Return Code: {} | Duration: {}ms\n\n",
                i + 1,
                entry.timestamp.format("%Y-%m-%d %H:%M:%S"),
                entry.command,
                if entry.success { "Success" } else { "Failed" },
                entry.return_code.map_or("N/A".to_string(), |c| c.to_string()),
                entry.duration_ms,
            ));
        }

        Ok(CallToolResult::success(vec![ContentBlock::text(output)]))
    }

    // ========================================================================
    // Directory Navigation Tools
    // ========================================================================

    #[tool(description = "Get the current working directory.")]
    async fn get_current_directory(&self) -> Result<CallToolResult, McpError> {
        let current_dir = self.current_dir.lock().await;
        Ok(CallToolResult::success(vec![ContentBlock::text(
            current_dir.display().to_string(),
        )]))
    }

    #[tool(description = "Change the current working directory.")]
    async fn change_directory(
        &self,
        Parameters(req): Parameters<ChangeDirectoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        let path = PathBuf::from(&req.path);

        // Resolve relative paths
        let absolute_path = if path.is_absolute() {
            path
        } else {
            let current = self.current_dir.lock().await;
            current.join(&path)
        };

        // Canonicalize to resolve .. and symlinks
        match absolute_path.canonicalize() {
            Ok(canonical_path) => {
                if canonical_path.is_dir() {
                    let mut current_dir = self.current_dir.lock().await;
                    *current_dir = canonical_path.clone();
                    Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                        "Changed directory to: {}",
                        canonical_path.display()
                    ))]))
                } else {
                    Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                        "Error: '{}' is not a directory",
                        req.path
                    ))]))
                }
            }
            Err(e) => Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error: Cannot access '{}': {}",
                req.path, e
            ))])),
        }
    }

    #[tool(description = "List files and directories in the specified path (or current directory if not specified).")]
    async fn list_directory(
        &self,
        Parameters(req): Parameters<ListDirectoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        let target_path = match &req.path {
            Some(p) => PathBuf::from(p),
            None => self.current_dir.lock().await.clone(),
        };

        // Resolve relative paths
        let absolute_path = if target_path.is_absolute() {
            target_path
        } else {
            let current = self.current_dir.lock().await;
            current.join(&target_path)
        };

        match std::fs::read_dir(&absolute_path) {
            Ok(entries) => {
                let mut dirs: Vec<String> = Vec::new();
                let mut files: Vec<String> = Vec::new();

                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if entry.path().is_dir() {
                        dirs.push(name);
                    } else {
                        files.push(name);
                    }
                }

                dirs.sort_by(|a, b| a.to_lowercase().cmp(&b.to_lowercase()));
                files.sort_by(|a, b| a.to_lowercase().cmp(&b.to_lowercase()));

                let mut output = format!("Contents of {}:\n\n", absolute_path.display());

                if !dirs.is_empty() {
                    output.push_str("Directories:\n");
                    for dir in &dirs {
                        output.push_str(&format!("  [dir] {}/\n", dir));
                    }
                    output.push('\n');
                }

                if !files.is_empty() {
                    output.push_str("Files:\n");
                    for file in &files {
                        output.push_str(&format!("  [file] {}\n", file));
                    }
                }

                if dirs.is_empty() && files.is_empty() {
                    output.push_str("(empty directory)");
                }

                Ok(CallToolResult::success(vec![ContentBlock::text(output)]))
            }
            Err(e) => Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error listing directory '{}': {}",
                absolute_path.display(),
                e
            ))])),
        }
    }

    // ========================================================================
    // File Operation Tools
    // ========================================================================

    #[tool(description = "Read the contents of a file. Optionally specify start_row and end_row for partial reading, or as_json to parse and pretty-print JSON.")]
    async fn read_file(
        &self,
        Parameters(req): Parameters<ReadFileRequest>,
    ) -> Result<CallToolResult, McpError> {
        let path = self.resolve_path(&req.path).await;

        // Check if file exists
        if !path.exists() {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error: File '{}' not found",
                req.path
            ))]));
        }

        // Check if it's a file
        if !path.is_file() {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error: '{}' is not a file",
                req.path
            ))]));
        }

        // Check file size
        match std::fs::metadata(&path) {
            Ok(metadata) => {
                if metadata.len() > MAX_FILE_SIZE {
                    return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                        "Error: File size ({} bytes) exceeds maximum allowed size ({} bytes)",
                        metadata.len(),
                        MAX_FILE_SIZE
                    ))]));
                }
            }
            Err(e) => {
                return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                    "Error reading file metadata: {}",
                    e
                ))]));
            }
        }

        // Read file content
        match std::fs::read_to_string(&path) {
            Ok(content) => {
                let lines: Vec<&str> = content.lines().collect();

                // Apply row selection if specified
                let selected_content = match (req.start_row, req.end_row) {
                    (Some(start), Some(end)) => {
                        let start = start.min(lines.len());
                        let end = (end + 1).min(lines.len());
                        lines[start..end].join("\n")
                    }
                    (Some(start), None) => {
                        let start = start.min(lines.len());
                        lines[start..].join("\n")
                    }
                    (None, Some(end)) => {
                        let end = (end + 1).min(lines.len());
                        lines[..end].join("\n")
                    }
                    (None, None) => content.clone(),
                };

                // Parse as JSON if requested
                let final_content = if req.as_json {
                    match serde_json::from_str::<serde_json::Value>(&selected_content) {
                        Ok(json) => serde_json::to_string_pretty(&json).unwrap_or(selected_content),
                        Err(e) => {
                            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                                "Error parsing JSON: {}",
                                e
                            ))]));
                        }
                    }
                } else {
                    selected_content
                };

                Ok(CallToolResult::success(vec![ContentBlock::text(final_content)]))
            }
            Err(e) => Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error reading file: {}",
                e
            ))])),
        }
    }

    #[tool(description = "Write content to a file. Use mode 'overwrite' to replace or 'append' to add to existing content.")]
    async fn write_file(
        &self,
        Parameters(req): Parameters<WriteFileRequest>,
    ) -> Result<CallToolResult, McpError> {
        let path = self.resolve_path(&req.path).await;

        // Create parent directories if they don't exist
        if let Some(parent) = path.parent() {
            if !parent.exists() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                        "Error creating directory '{}': {}",
                        parent.display(),
                        e
                    ))]));
                }
            }
        }

        // Normalize newlines
        let content = req.content.replace("\r\n", "\n");

        let result = match req.mode.as_str() {
            "append" => {
                use std::fs::OpenOptions;
                use std::io::Write;

                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .and_then(|mut file| file.write_all(content.as_bytes()))
            }
            _ => std::fs::write(&path, &content),
        };

        match result {
            Ok(()) => Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "Successfully wrote {} bytes to '{}'",
                content.len(),
                path.display()
            ))])),
            Err(e) => Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error writing file: {}",
                e
            ))])),
        }
    }

    #[tool(description = "Insert content at specific row(s) in a file. Specify either 'row' for a single row or 'rows' for multiple rows.")]
    async fn insert_file_content(
        &self,
        Parameters(req): Parameters<InsertFileContentRequest>,
    ) -> Result<CallToolResult, McpError> {
        let path = self.resolve_path(&req.path).await;

        // Determine target rows
        let target_rows: Vec<usize> = match (req.row, req.rows) {
            (Some(row), _) => vec![row],
            (_, Some(rows)) => rows,
            (None, None) => {
                return Ok(CallToolResult::error(vec![ContentBlock::text(
                    "Error: Must specify either 'row' or 'rows' parameter",
                )]));
            }
        };

        // Read existing content or create empty
        let mut lines: Vec<String> = if path.exists() {
            std::fs::read_to_string(&path)
                .map_err(|e| format!("Error reading file: {}", e))
                .map(|content| content.lines().map(String::from).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        // Insert content at specified rows (process in reverse to maintain indices)
        let mut sorted_rows = target_rows.clone();
        sorted_rows.sort_by(|a, b| b.cmp(a));

        for row in &sorted_rows {
            let insert_index = (*row).min(lines.len());
            lines.insert(insert_index, req.content.clone());
        }

        // Write back
        if let Err(e) = std::fs::write(&path, lines.join("\n")) {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error writing file: {}",
                e
            ))]));
        }

        Ok(CallToolResult::success(vec![ContentBlock::text(format!(
            "Successfully inserted content at row(s): {:?}",
            target_rows
        ))]))
    }

    #[tool(description = "Delete content from specific row(s) in a file. Optionally specify 'substring' to delete only that substring within the rows.")]
    async fn delete_file_content(
        &self,
        Parameters(req): Parameters<DeleteFileContentRequest>,
    ) -> Result<CallToolResult, McpError> {
        let path = self.resolve_path(&req.path).await;

        if !path.exists() {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error: File '{}' not found",
                req.path
            ))]));
        }

        // Determine target rows
        let target_rows: Vec<usize> = match (req.row, req.rows) {
            (Some(row), _) => vec![row],
            (_, Some(rows)) => rows,
            (None, None) => {
                return Ok(CallToolResult::error(vec![ContentBlock::text(
                    "Error: Must specify either 'row' or 'rows' parameter",
                )]));
            }
        };

        let content = match std::fs::read_to_string(&path) {
            Ok(c) => c,
            Err(e) => {
                return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                    "Error reading file: {}",
                    e
                ))]));
            }
        };

        let mut lines: Vec<String> = content.lines().map(String::from).collect();

        match &req.substring {
            Some(substring) => {
                // Delete substring within specified rows
                for &row in &target_rows {
                    if row < lines.len() {
                        lines[row] = lines[row].replace(substring, "");
                    }
                }
            }
            None => {
                // Delete entire rows (process in reverse to maintain indices)
                let mut sorted_rows = target_rows.clone();
                sorted_rows.sort_by(|a, b| b.cmp(a));
                for row in sorted_rows {
                    if row < lines.len() {
                        lines.remove(row);
                    }
                }
            }
        }

        if let Err(e) = std::fs::write(&path, lines.join("\n")) {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error writing file: {}",
                e
            ))]));
        }

        Ok(CallToolResult::success(vec![ContentBlock::text(format!(
            "Successfully deleted content at row(s): {:?}",
            target_rows
        ))]))
    }

    #[tool(description = "Update content at specific row(s) in a file. Optionally specify 'substring' to replace only that substring within the rows.")]
    async fn update_file_content(
        &self,
        Parameters(req): Parameters<UpdateFileContentRequest>,
    ) -> Result<CallToolResult, McpError> {
        let path = self.resolve_path(&req.path).await;

        if !path.exists() {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error: File '{}' not found",
                req.path
            ))]));
        }

        // Determine target rows
        let target_rows: Vec<usize> = match (req.row, req.rows) {
            (Some(row), _) => vec![row],
            (_, Some(rows)) => rows,
            (None, None) => {
                return Ok(CallToolResult::error(vec![ContentBlock::text(
                    "Error: Must specify either 'row' or 'rows' parameter",
                )]));
            }
        };

        let content = match std::fs::read_to_string(&path) {
            Ok(c) => c,
            Err(e) => {
                return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                    "Error reading file: {}",
                    e
                ))]));
            }
        };

        let mut lines: Vec<String> = content.lines().map(String::from).collect();

        match &req.substring {
            Some(substring) => {
                // Replace substring within specified rows
                for &row in &target_rows {
                    if row < lines.len() {
                        lines[row] = lines[row].replace(substring, &req.content);
                    }
                }
            }
            None => {
                // Replace entire rows
                for &row in &target_rows {
                    if row < lines.len() {
                        lines[row] = req.content.clone();
                    }
                }
            }
        }

        if let Err(e) = std::fs::write(&path, lines.join("\n")) {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error writing file: {}",
                e
            ))]));
        }

        Ok(CallToolResult::success(vec![ContentBlock::text(format!(
            "Successfully updated content at row(s): {:?}",
            target_rows
        ))]))
    }

    // ========================================================================
    // Helper Methods
    // ========================================================================

    async fn resolve_path(&self, path: &str) -> PathBuf {
        let path = PathBuf::from(path);
        if path.is_absolute() {
            path
        } else {
            let current = self.current_dir.lock().await;
            current.join(path)
        }
    }
}

// ============================================================================
// Server Handler Implementation
// ============================================================================

#[tool_handler(router = self.tool_router)]
impl ServerHandler for RustTermServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_protocol_version(ProtocolVersion::LATEST)
            .with_instructions(
                "RustTerm MCP Server - Execute terminal commands and manage files. \
                 Available tools: execute_command, get_command_history, get_current_directory, \
                 change_directory, list_directory, read_file, write_file, insert_file_content, \
                 delete_file_content, update_file_content.",
            )
    }
}

// ============================================================================
// Main Entry Point
// ============================================================================

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("rustterm_mcp=info".parse()?),
        )
        .with_writer(std::io::stderr)
        .init();

    info!("Starting RustTerm MCP Server v{}", env!("CARGO_PKG_VERSION"));

    // Create and run the server with stdio transport
    let service = RustTermServer::new()
        .serve(stdio())
        .await
        .inspect_err(|e| {
            eprintln!("Error starting server: {}", e);
        })?;

    service.waiting().await?;

    Ok(())
}
