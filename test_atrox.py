#!/usr/bin/env python3
"""
测试亚托克斯5角色的故事生成功能
角色设定：身披黑色恶魔铠甲、红色瞳孔，背后黑暗巨翼，手持炽红巨剑的暗裔战士；身形高大，肌肉紧绷，面容被战盔遮挡，气质冷酷寡言
配置：LoRA亚托克斯5，Words/Page: 35，其他默认
"""

import asyncio
import httpx
import json

# 测试配置
TEST_CONFIG = {
    "character_name": "亚托克斯",
    "input_text": "角色设定：身披黑色恶魔铠甲、红色瞳孔，背后黑暗巨翼，手持炽红巨剑的暗裔战士；身形高大，肌肉紧绷，面容被战盔遮挡，气质冷酷寡言。亚托克斯在符文大陆的战场上挥舞着他的暗裔屠刀，寻找着值得尊敬的对手。他走过废墟和战场，黑暗巨翼在风中微微摆动，炽红的巨剑散发着不祥的光芒。",
    "num_pages": 6,
    "target_words": 35,
    "character_canon": {
        "appearance": {
            "body": "身形高大，肌肉紧绷",
            "armor": "黑色恶魔铠甲，战盔遮挡面容",
            "eyes": "红色瞳孔",
            "wings": "背后黑暗巨翼",
            "weapon": "炽红巨剑，暗裔屠刀"
        },
        "personality": "冷酷寡言，寻找值得尊敬的对手",
        "species": "暗裔战士"
    },
    "enable_canon_mode": True,
    "character_mode": "text",
    "lora_name": "亚托克斯5",
    "lora_scale": 1.0,
    "negative_prompt": "",
    "seed": None,
    "num_inference_steps": 20,
    "guidance_scale": 7.5
}

async def test_story_generation():
    """测试故事生成API"""
    url = "http://localhost:8000/api/story/generate"

    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.post(url, json=TEST_CONFIG)
        if response.status_code == 200:
            result = response.json()
            print("✅ 故事生成成功!")
            print(f"生成页面数: {len(result['pages'])}")
            print(f"图片蓝本: {result['image_blueprint']}")

            # 打印生成的故事
            print("\n📖 生成的故事:")
            for i, page in enumerate(result['pages']):
                print(f"Page {page['page']}: {page['text']}")

            return result
        else:
            print(f"❌ 故事生成失败: {response.status_code}")
            print(f"错误信息: {response.text}")
            return None

async def test_image_generation(story_result):
    """测试图片生成API"""
    if not story_result:
        return

    # 为第一页生成图片
    page1 = story_result['pages'][0]

    image_config = {
        "scene_text": page1['text'],
        "character_blueprint": story_result['image_blueprint'],
        "character_mode": TEST_CONFIG['character_mode'],
        "lora_name": TEST_CONFIG['lora_name'],
        "lora_scale": TEST_CONFIG['lora_scale'],
        "negative_prompt": TEST_CONFIG['negative_prompt'],
        "seed": TEST_CONFIG['seed'],
        "num_inference_steps": TEST_CONFIG['num_inference_steps'],
        "guidance_scale": TEST_CONFIG['guidance_scale'],
        "enable_canon_mode": TEST_CONFIG['enable_canon_mode'],
        "character_canon": TEST_CONFIG['character_canon']
    }

    url = "http://localhost:8000/api/image/generate"

    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.post(url, json=image_config)
        if response.status_code == 200:
            result = response.json()
            print("✅ 图片生成成功!")
            print(f"图片Base64长度: {len(result['image_base64'])}")
            print(f"使用的种子: {result['seed']}")

            # 保存图片到文件
            import base64
            image_data = result['image_base64'].split(',')[1]  # 去掉data:image/png;base64,前缀
            with open('/home/reggie/vscode_folder/story_gen/test_atrox.png', 'wb') as f:
                f.write(base64.b64decode(image_data))
            print("💾 图片已保存到: /home/reggie/vscode_folder/story_gen/test_atrox.png")

            return result
        else:
            print(f"❌ 图片生成失败: {response.status_code}")
            print(f"错误信息: {response.text}")
            return None

async def main():
    print("🚀 开始测试亚托克斯5角色生成...")
    print(f"📋 配置: LoRA={TEST_CONFIG['lora_name']}, Words/Page={TEST_CONFIG['target_words']}")
    print(f"🎭 角色设定: {TEST_CONFIG['character_canon']['appearance']['armor']}")

    # 测试故事生成
    story_result = await test_story_generation()

    # 测试图片生成
    image_result = await test_image_generation(story_result)

    print("\n🎉 测试完成!")
    if story_result and image_result:
        print("✅ 所有测试通过!")
    else:
        print("❌ 部分测试失败，请检查日志")

if __name__ == "__main__":
    asyncio.run(main())