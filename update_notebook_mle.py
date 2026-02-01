import json

# 读取notebook
with open('Simulation_growth_miracle copyy.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 更新所有调用fit_amf_model_mle的地方，移除fix_x_init参数
replacements = [
    # 模拟数据测试
    (
        """fit_result_mle = fit_amf_model_mle(y_data_sim, 
                                              n_samples=2000, n_chains=2, 
                                              fix_x_init=True, 
                                              fixed_x_init_value=0.05)""",
        "fit_result_mle = fit_amf_model_mle(y_data_sim)"
    ),
    # 发展中国家循环
    (
        """fit_result_mle = fit_amf_model_mle(country_data, 
                                              fix_x_init=True, 
                                              fixed_x_init_value=initial_growth)""",
        "fit_result_mle = fit_amf_model_mle(country_data)"
    ),
    # 发达国家循环
    (
        """fit_result_mle = fit_amf_model_mle(country_data, 
                                              fix_x_init=True, 
                                              fixed_x_init_value=initial_growth)""",
        "fit_result_mle = fit_amf_model_mle(country_data)"
    ),
]

# 遍历所有cells
for cell in nb['cells']:
    if cell.get('cell_type') == 'code':
        source = cell.get('source', [])
        if isinstance(source, list):
            source_text = ''.join(source)
        else:
            source_text = source
        
        # 替换所有出现的fix_x_init参数
        for old, new in replacements:
            source_text = source_text.replace(old, new)
        
        # 更新cell源代码
        if isinstance(source, list):
            cell['source'] = source_text.split('\n')
            # 修复最后一行（如果不是空的）
            if cell['source'] and cell['source'][-1] == '':
                cell['source'] = cell['source'][:-1]
            # 添加换行符
            cell['source'] = [line + '\n' for line in cell['source'][:-1]] + [cell['source'][-1]]
        else:
            cell['source'] = source_text

# 保存更新的notebook
with open('Simulation_growth_miracle copyy.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook updated successfully!")
