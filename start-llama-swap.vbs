Set fso = CreateObject("Scripting.FileSystemObject")
Set ws = CreateObject("WScript.Shell")

' 获取当前脚本所在目录 (即 C:\Users\zion\Apps\llm)
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)

' 切换工作目录，确保 config.yaml 里的相对路径 (./models/...) 不会报错
ws.CurrentDirectory = scriptDir

' 0 表示完全隐藏黑框窗口，False 表示不阻塞 VBS 退出
ws.Run "llama-swap --config """ & scriptDir & "\config.yaml"" --listen 127.0.0.1:8080", 0, False

Set ws = Nothing
Set fso = Nothing