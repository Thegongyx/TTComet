# 乒乓彗星（TTComet）隐私政策 / Privacy Policy

最后更新 / Last Updated: 2026-12-18

## 中文（简体）

**乒乓彗星（TTComet）** 由个人开发者许强（Xu Qiang）开发和维护。我们非常重视你的隐私与视频数据安全。本隐私政策适用于 Android、iOS 和 HarmonyOS 版本的乒乓彗星应用。

### 1. 完全端侧处理
- 所有乒乓球检测、轨迹拟合、回合分割、比分计算、智能音频处理与视觉特效渲染均在你的设备本地完成。
- 我们**不会**将你的视频、帧图像、检测结果、日志或分析数据上传到任何开发者服务器或第三方云端。
- 应用无需注册或登录账号即可使用主要视频编辑功能。

### 2. 我们不收集的个人信息
- 我们不收集姓名、手机号、邮箱地址、位置信息、通讯录、设备标识符（如广告 ID）、IMEI 或其他个人身份信息。
- 应用内不包含第三方广告 SDK、行为分析 SDK 或用户追踪 SDK。
- 所有视频分析与导出结果仅保存在你的设备本地。

### 3. 权限与本地数据说明
- **读取/选择视频**：仅用于导入你主动选择进行剪辑的视频文件；Android 和 HarmonyOS 使用系统文件/媒体选择器，iOS 使用系统照片选择器。
- **保存视频**：仅用于将你导出的高光视频保存到系统相册/媒体库。
- **本地偏好与免费次数**：语言设置、自定义预设和免费导出次数仅保存在设备本地（Android SharedPreferences、iOS UserDefaults/Keychain、HarmonyOS 本地存储）。
- **后台运行/通知（Android、HarmonyOS）**：用于在长视频处理过程中保持前台服务运行、显示处理进度通知，以及避免锁屏中断。Android 仅声明通知、前台服务（dataSync / mediaProcessing）和唤醒锁权限；不申请位置、相机、麦克风、通讯录等敏感权限。

### 4. 应用内订阅与支付
- **Android（Google Play）**：订阅购买、续期、取消与付款由 Google Play Billing 处理。开发者无法获取你的完整支付卡信息或 Google 账号密码。你可以在 Google Play「付款和订阅」中管理或取消订阅。
- **iOS（App Store）**：订阅购买、续期、取消与付款由 Apple App Store / StoreKit 处理。开发者无法获取你的支付卡信息或 Apple ID 密码。你可以在 iOS「设置 → Apple 账户 → 订阅」中管理或取消订阅。
- **HarmonyOS（华为应用市场）**：订阅购买、续期、取消与付款由华为应用内支付服务（IAP）处理。开发者无法获取你的支付卡信息或华为账号密码。你可以在华为账号「付款与账单 → 订阅」中管理或取消订阅。
- 应用会从对应平台查询当前有效的订阅状态以解锁 Pro 功能；该过程仅用于验证购买权益。

### 5. 第三方服务
应用为完成应用内购买、验证和恢复购买，会使用对应应用商店的平台服务：
- Google Play Services / Google Play Billing（Android）
- Apple App Store / StoreKit（iOS）
- 华为 AppGallery Connect / IAP Kit（HarmonyOS）

这些平台服务对交易信息的处理受其各自隐私政策约束；开发者不会额外收集或保存你的支付信息。

### 6. 数据共享与安全
- 我们不会出售、出租或向第三方共享你的个人数据。
- 应用没有自建后端账号系统或云同步服务。
- 视频与本地缓存保存在你的设备上，由操作系统沙盒保护；卸载应用或清除应用数据会删除本地设置、缓存与历史记录（系统相册中已导出的视频不会被删除）。

### 7. 儿童隐私
应用不面向 13 周岁以下儿童，也不会有意收集儿童的个人信息。如果你认为我们意外收集了相关信息，请通过下方联系方式联系我们。

### 8. 隐私政策更新
如本政策发生重大变更，我们会更新本页面并修改“最后更新”日期。继续使用应用即表示你同意更新后的政策。

### 9. 联系我们
如对本隐私政策或数据处理有任何疑问，请通过以下方式联系：
- 邮箱：xu3521978@hotmail.com
- 问题反馈：https://github.com/Thegongyx/TTComet/issues

---

## English

**TTComet (Table Tennis Comet)** is developed and maintained by individual developer Xu Qiang. We take your privacy and video data security seriously. This Privacy Policy applies to the Android, iOS, and HarmonyOS versions of TTComet.

### 1. Fully On-Device Processing
- All table tennis detection, trajectory fitting, rally segmentation, score calculation, smart audio processing, and visual effects rendering run locally on your device.
- We **never** upload your videos, frames, detection results, logs, or analytics data to any developer server or third-party cloud.
- No account registration or sign-in is required to use the main video editing features.

### 2. Personal Data We Do Not Collect
- We do not collect your name, phone number, email address, location, contacts, advertising ID, IMEI, or other personally identifiable information.
- The app contains no third-party advertising SDKs, behavioral analytics SDKs, or user tracking SDKs.
- All video analysis and exported results stay solely on your device.

### 3. Permissions and Local Storage
- **Video read/selection**: Used only to import videos you explicitly select for editing. Android and HarmonyOS use system file/media pickers; iOS uses the system photo picker.
- **Video write/save**: Used only to save your exported highlight videos to the system gallery/media library.
- **Local preferences and free-trial counter**: Language settings, custom presets, and free-export counts are stored locally on your device (Android SharedPreferences, iOS UserDefaults/Keychain, HarmonyOS local storage).
- **Background processing/notifications (Android, HarmonyOS)**: Used to keep long video processing running, show progress notifications, and avoid interruption when the screen is locked. On Android, the app requests only notification, foreground service (dataSync / mediaProcessing), and wake-lock permissions; it does not request location, camera, microphone, contacts, or other sensitive permissions.

### 4. In-App Subscriptions and Payments
- **Android (Google Play)**: Subscription purchases, renewals, cancellations, and payments are processed by Google Play Billing. The developer does not have access to your full payment card details or Google Account password. You can manage or cancel subscriptions in Google Play > Payments & subscriptions.
- **iOS (App Store)**: Subscription purchases, renewals, cancellations, and payments are processed by Apple App Store / StoreKit. The developer does not have access to your payment card details or Apple ID password. You can manage or cancel subscriptions in iOS Settings > Apple Account > Subscriptions.
- **HarmonyOS (Huawei AppGallery)**: Subscription purchases, renewals, cancellations, and payments are processed by Huawei In-App Purchases (IAP). The developer does not have access to your payment card details or Huawei Account password. You can manage or cancel subscriptions in Huawei Account > Payments & billing > Subscriptions.
- The app queries the current active subscription status from the relevant store only to unlock Pro features and verify entitlements.

### 5. Third-Party Services
To process, verify, and restore in-app purchases, the app uses the platform services of the relevant app store:
- Google Play Services / Google Play Billing (Android)
- Apple App Store / StoreKit (iOS)
- Huawei AppGallery Connect / IAP Kit (HarmonyOS)

The processing of transaction information by these platform services is governed by their respective privacy policies. The developer does not additionally collect or store your payment information.

### 6. Data Sharing and Security
- We do not sell, rent, or share your personal data with third parties.
- The app has no developer-operated account backend or cloud sync service.
- Videos and local caches are stored on your device and protected by the operating system sandbox. Uninstalling the app or clearing app data removes local settings, caches, and history (videos already exported to the system gallery are not deleted).

### 7. Children's Privacy
The app is not directed to children under 13, and we do not knowingly collect personal information from children. If you believe we have inadvertently collected such information, please contact us using the details below.

### 8. Changes to This Policy
If we make material changes to this policy, we will update this page and revise the "Last Updated" date. Continued use of the app constitutes acceptance of the updated policy.

### 9. Contact Us
If you have any questions about this Privacy Policy or data processing, please contact us:
- Email: xu3521978@hotmail.com
- Issues: https://github.com/Thegongyx/TTComet/issues
