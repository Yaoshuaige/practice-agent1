def tool_calculate_gpa(score_list: list[float]) -> str:
    """根据给定的成绩列表，计算平均分与对应绩点(GPA)"""
    if not score_list:
        return "成绩列表为空，无法计算"
    if any(not isinstance(s, (int, float)) or not 0 <= s <= 100 for s in score_list):
        return "成绩必须为 0 到 100 之间的数字"
    avg = sum(score_list) / len(score_list)
    gpa = (avg / 10) - 5 if avg >= 60 else 0.0
    return f"平均成绩为 {avg:.1f} 分，折合绩点为 {max(gpa, 0.0):.2f}"

def tool_query_card_balance(student_id: str) -> str:
    """根据学号查询校园一卡通实时余额"""
    mock_db = {"2021001": "余额 128.50 元（正常）", "2021002": "余额 3.20 元（余额不足）"}
    return mock_db.get(student_id, f"未查询到学号 {student_id} 的一卡通记录")

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "tool_calculate_gpa",
            "description": "根据给定的各科成绩列表，计算平均分与折合绩点(GPA)",
            "parameters": {
                "type": "object",
                "properties": {"score_list": {"type": "array", "items": {"type": "number"}, "description": "分数列表，如 [85, 90]"}},
                "required": ["score_list"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_query_card_balance",
            "description": "根据学号查询校园一卡通的实时余额与状态",
            "parameters": {
                "type": "object",
                "properties": {"student_id": {"type": "string", "description": "学生学号，如 2021001"}},
                "required": ["student_id"],
            },
        },
    },
]

tool_map = {
    "tool_calculate_gpa": tool_calculate_gpa,
    "tool_query_card_balance": tool_query_card_balance,
}