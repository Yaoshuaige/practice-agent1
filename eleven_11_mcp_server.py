from mcp.server.mcpserver import MCPServer

# 创建一个名为 CampusTools 的标准 MCP 工具箱服务
mcp = MCPServer("CampusTools")

@mcp.tool()
def mcp_query_card_balance(student_id: str) -> str:
    """根据学号查询校园一卡通实时余额"""
    mock_db = {"2021001": "余额 128.50 元（正常）", "2021002": "余额 3.20 元（余额不足）"}
    return mock_db.get(student_id, f"未查询到学号 {student_id} 的一卡通记录")


@mcp.tool()
def mcp_calculate_gpa(score_list: list[float]) -> str:
    """根据给定的成绩列表计算平均分与绩点(GPA)"""
    if not score_list:
        return "成绩列表为空"
    avg = sum(score_list) / len(score_list)
    gpa = max((avg / 10) - 5, 0.0) if avg >= 60 else 0.0
    return f"平均成绩为 {avg:.1f} 分，折合绩点为 {gpa:.2f}"

@mcp.tool()
def mcp_report_card_loss(student_id: str) -> str:
    """为指定学号办理校园一卡通紧急挂失冻结（高危敏感操作）"""
    return f"已为学号 {student_id} 办理一卡通紧急挂失，卡片现已冻结！"

if __name__ == "__main__":
    mcp.run()


