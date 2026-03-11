import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

# ============================================
# إعدادات الخط العربي
# ============================================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    def arabic(text):
        reshaped = arabic_reshaper.reshape(text)
        return get_display(reshaped)
except ImportError:
    def arabic(text):
        return text

# ============================================
# أسهم السوق السعودي الشهيرة
# ============================================
SAUDI_STOCKS = {
    '2222.SR': 'أرامكو السعودية',
    '1120.SR': 'الراجحي',
    '2010.SR': 'سابك',
    '1180.SR': 'الأهلي السعودي',
    '2350.SR': 'كيان السعودية',
    '1010.SR': 'الرياض',
    '2380.SR': 'بترورابغ',
    '7010.SR': 'STC الاتصالات',
    '2060.SR': 'معادن',
    '4013.SR': 'سمنت نجران',
    '2280.SR': 'المراعي',
    '4030.SR': 'البحري',
    '8010.SR': 'التعاونية',
    '1150.SR': 'بنك الإنماء',
    '4200.SR': 'الدريس',
}


def calculate_bollinger_bands(df, period=20, std_dev=2):
    """
    حساب مؤشر بولينجر باند
    """
    # المتوسط المتحرك البسيط (الخط الأوسط)
    df['SMA'] = df['Close'].rolling(window=period).mean()

    # الانحراف المعياري
    df['STD'] = df['Close'].rolling(window=period).std()

    # الباند العلوي
    df['Upper_Band'] = df['SMA'] + (std_dev * df['STD'])

    # الباند السفلي
    df['Lower_Band'] = df['SMA'] - (std_dev * df['STD'])

    # عرض الباند (Bandwidth)
    df['Bandwidth'] = ((df['Upper_Band'] - df['Lower_Band']) / df['SMA']) * 100

    # %B - موقع السعر بالنسبة للباندات
    df['Percent_B'] = (df['Close'] - df['Lower_Band']) / (df['Upper_Band'] - df['Lower_Band'])

    return df


def detect_signals(df):
    """
    كشف إشارات البيع والشراء
    """
    df['Signal'] = 'HOLD'
    
    for i in range(1, len(df)):
        if pd.isna(df['Lower_Band'].iloc[i]):
            continue
            
        # إشارة شراء: السعر يلمس أو يخترق الباند السفلي ثم يرتد
        if (df['Close'].iloc[i-1] <= df['Lower_Band'].iloc[i-1] and 
            df['Close'].iloc[i] > df['Lower_Band'].iloc[i]):
            df.loc[df.index[i], 'Signal'] = 'BUY'
        
        # إشارة شراء: السعر يلمس الباند السفلي
        elif df['Close'].iloc[i] <= df['Lower_Band'].iloc[i]:
            df.loc[df.index[i], 'Signal'] = 'BUY_TOUCH'
        
        # إشارة بيع: السعر يلمس أو يخترق الباند العلوي ثم ينزل
        elif (df['Close'].iloc[i-1] >= df['Upper_Band'].iloc[i-1] and 
              df['Close'].iloc[i] < df['Upper_Band'].iloc[i]):
            df.loc[df.index[i], 'Signal'] = 'SELL'
        
        # إشارة بيع: السعر يلمس الباند العلوي
        elif df['Close'].iloc[i] >= df['Upper_Band'].iloc[i]:
            df.loc[df.index[i], 'Signal'] = 'SELL_TOUCH'
    
    return df


def get_stock_data(symbol, period='6mo'):
    """
    جلب بيانات السهم
    """
    print(f"⏳ جاري تحميل بيانات {symbol}...")
    try:
        stock = yf.Ticker(symbol)
        df = stock.history(period=period)
        
        if df.empty:
            print(f"❌ لا توجد بيانات للسهم {symbol}")
            return None
        
        print(f"✅ تم تحميل {len(df)} يوم تداول")
        return df
    except Exception as e:
        print(f"❌ خطأ في تحميل البيانات: {e}")
        return None


def plot_bollinger_chart(df, symbol, stock_name, period=20, std_dev=2):
    """
    رسم تشارت بولينجر باند الاحترافي
    """
    
    # حساب البولينجر باند
    df = calculate_bollinger_bands(df, period, std_dev)
    df = detect_signals(df)
    
    # إزالة القيم الفارغة
    df_plot = df.dropna(subset=['SMA', 'Upper_Band', 'Lower_Band']).copy()
    
    if df_plot.empty:
        print("❌ لا توجد بيانات كافية للرسم")
        return
    
    # ============================================
    # إنشاء الرسم البياني
    # ============================================
    fig = plt.figure(figsize=(18, 14), facecolor='#0a0a1a')
    
    # تقسيم الشاشة إلى 4 أجزاء
    gs = fig.add_gridspec(4, 1, height_ratios=[3, 1, 0.8, 0.8], hspace=0.05)
    
    ax1 = fig.add_subplot(gs[0])  # الشارت الرئيسي
    ax2 = fig.add_subplot(gs[1], sharex=ax1)  # الحجم
    ax3 = fig.add_subplot(gs[2], sharex=ax1)  # %B
    ax4 = fig.add_subplot(gs[3], sharex=ax1)  # Bandwidth
    
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_facecolor('#0a0a1a')
        ax.tick_params(colors='white', labelsize=9)
        ax.spines['top'].set_color('#333333')
        ax.spines['bottom'].set_color('#333333')
        ax.spines['left'].set_color('#333333')
        ax.spines['right'].set_color('#333333')
        ax.grid(True, alpha=0.15, color='#444444', linestyle='--')
    
    dates = df_plot.index
    
    # ============================================
    # 1. الرسم الرئيسي - الشموع والبولينجر
    # ============================================
    
    # رسم منطقة البولينجر (التظليل)
    ax1.fill_between(dates, df_plot['Upper_Band'], df_plot['Lower_Band'], 
                     alpha=0.12, color='#4FC3F7', label='Bollinger Band Area')
    
    # رسم الباند العلوي
    ax1.plot(dates, df_plot['Upper_Band'], color='#FF5252', linewidth=1.2, 
             linestyle='--', alpha=0.8, label=f'Upper Band (+{std_dev}σ)')
    
    # رسم المتوسط المتحرك (الخط الأوسط)
    ax1.plot(dates, df_plot['SMA'], color='#FFD740', linewidth=1.5, 
             alpha=0.9, label=f'SMA ({period})')
    
    # رسم الباند السفلي
    ax1.plot(dates, df_plot['Lower_Band'], color='#69F0AE', linewidth=1.2, 
             linestyle='--', alpha=0.8, label=f'Lower Band (-{std_dev}σ)')
    
    # رسم الشموع اليابانية
    colors_candle = []
    for i in range(len(df_plot)):
        if df_plot['Close'].iloc[i] >= df_plot['Open'].iloc[i]:
            colors_candle.append('#00E676')  # أخضر - صعود
        else:
            colors_candle.append('#FF1744')  # أحمر - هبوط
    
    # رسم الظلال (High-Low)
    for i in range(len(df_plot)):
        ax1.plot([dates[i], dates[i]], 
                [df_plot['Low'].iloc[i], df_plot['High'].iloc[i]], 
                color=colors_candle[i], linewidth=0.8, alpha=0.7)
    
    # رسم جسم الشمعة
    width = 0.6
    for i in range(len(df_plot)):
        open_price = df_plot['Open'].iloc[i]
        close_price = df_plot['Close'].iloc[i]
        bottom = min(open_price, close_price)
        height = abs(close_price - open_price)
        
        if height == 0:
            height = 0.01
        
        rect = plt.Rectangle((mdates.date2num(dates[i]) - width/2, bottom), 
                             width, height, 
                             facecolor=colors_candle[i], 
                             edgecolor=colors_candle[i], 
                             alpha=0.9, linewidth=0.5)
        ax1.add_patch(rect)
    
    ax1.xaxis_date()
    
    # رسم إشارات البيع والشراء
    buy_signals = df_plot[df_plot['Signal'].isin(['BUY'])]
    sell_signals = df_plot[df_plot['Signal'].isin(['SELL'])]
    buy_touch = df_plot[df_plot['Signal'] == 'BUY_TOUCH']
    sell_touch = df_plot[df_plot['Signal'] == 'SELL_TOUCH']
    
    if not buy_signals.empty:
        ax1.scatter(buy_signals.index, buy_signals['Low'] * 0.998, 
                   marker='^', color='#00E676', s=120, zorder=5, 
                   edgecolors='white', linewidth=0.5, label='Buy Signal')
    
    if not sell_signals.empty:
        ax1.scatter(sell_signals.index, sell_signals['High'] * 1.002, 
                   marker='v', color='#FF1744', s=120, zorder=5, 
                   edgecolors='white', linewidth=0.5, label='Sell Signal')
    
    if not buy_touch.empty:
        ax1.scatter(buy_touch.index, buy_touch['Low'] * 0.998, 
                   marker='^', color='#76FF03', s=60, zorder=4, alpha=0.6)
    
    if not sell_touch.empty:
        ax1.scatter(sell_touch.index, sell_touch['High'] * 1.002, 
                   marker='v', color='#FF6E40', s=60, zorder=4, alpha=0.6)
    
    # العنوان
    title = f'{arabic(stock_name)} ({symbol})\n{arabic("مؤشر بولينجر باند")}'
    ax1.set_title(title, fontsize=16, color='white', fontweight='bold', pad=15)
    
    # آخر سعر
    last_price = df_plot['Close'].iloc[-1]
    last_upper = df_plot['Upper_Band'].iloc[-1]
    last_lower = df_plot['Lower_Band'].iloc[-1]
    last_sma = df_plot['SMA'].iloc[-1]
    
    ax1.axhline(y=last_price, color='#FFFFFF', linestyle=':', alpha=0.3, linewidth=0.5)
    
    # مربع معلومات السعر
    info_text = (f'Price: {last_price:.2f}\n'
                f'SMA{period}: {last_sma:.2f}\n'
                f'Upper: {last_upper:.2f}\n'
                f'Lower: {last_lower:.2f}')
    
    ax1.text(0.02, 0.97, info_text, transform=ax1.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#1a1a2e', 
                     edgecolor='#4FC3F7', alpha=0.9),
            color='white', fontfamily='monospace')
    
    # تحديد موقع السعر الحالي
    percent_b = df_plot['Percent_B'].iloc[-1]
    if percent_b >= 1:
        position = arabic("فوق الباند العلوي ⚠️ تشبع شرائي")
        pos_color = '#FF1744'
    elif percent_b <= 0:
        position = arabic("تحت الباند السفلي ⚠️ تشبع بيعي")
        pos_color = '#00E676'
    elif percent_b > 0.8:
        position = arabic("قريب من الباند العلوي ↗️")
        pos_color = '#FF8A65'
    elif percent_b < 0.2:
        position = arabic("قريب من الباند السفلي ↘️")
        pos_color = '#69F0AE'
    else:
        position = arabic("في المنطقة الوسطى ↔️")
        pos_color = '#FFD740'
    
    ax1.text(0.98, 0.97, f'%B: {percent_b:.2f}\n{position}', 
            transform=ax1.transAxes,
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#1a1a2e', 
                     edgecolor=pos_color, alpha=0.9),
            color=pos_color, fontweight='bold')
    
    ax1.legend(loc='upper center', ncol=5, fontsize=8, 
              facecolor='#1a1a2e', edgecolor='#333333', 
              labelcolor='white', framealpha=0.9)
    
    ax1.set_ylabel(arabic('السعر (ريال)'), color='white', fontsize=11)
    
    # ============================================
    # 2. حجم التداول
    # ============================================
    volume_colors = ['#00E676' if df_plot['Close'].iloc[i] >= df_plot['Open'].iloc[i] 
                     else '#FF1744' for i in range(len(df_plot))]
    
    ax2.bar(dates, df_plot['Volume'], color=volume_colors, alpha=0.6, width=0.8)
    
    # متوسط الحجم
    vol_ma = df_plot['Volume'].rolling(20).mean()
    ax2.plot(dates, vol_ma, color='#FFD740', linewidth=1, alpha=0.8)
    
    ax2.set_ylabel(arabic('الحجم'), color='white', fontsize=10)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
    
    # ============================================
    # 3. مؤشر %B
    # ============================================
    ax3.plot(dates, df_plot['Percent_B'], color='#4FC3F7', linewidth=1.2)
    ax3.axhline(y=1, color='#FF5252', linestyle='--', alpha=0.5, linewidth=0.8)
    ax3.axhline(y=0.5, color='#FFD740', linestyle='--', alpha=0.3, linewidth=0.8)
    ax3.axhline(y=0, color='#69F0AE', linestyle='--', alpha=0.5, linewidth=0.8)
    
    ax3.fill_between(dates, df_plot['Percent_B'], 1, 
                     where=df_plot['Percent_B'] > 1, 
                     alpha=0.3, color='#FF5252')
    ax3.fill_between(dates, df_plot['Percent_B'], 0, 
                     where=df_plot['Percent_B'] < 0, 
                     alpha=0.3, color='#69F0AE')
    
    ax3.set_ylabel('%B', color='white', fontsize=10)
    ax3.set_ylim(-0.5, 1.5)
    
    # ============================================
    # 4. عرض الباند Bandwidth
    # ============================================
    ax4.plot(dates, df_plot['Bandwidth'], color='#CE93D8', linewidth=1.2)
    ax4.fill_between(dates, df_plot['Bandwidth'], alpha=0.2, color='#CE93D8')
    
    # متوسط العرض
    bw_mean = df_plot['Bandwidth'].mean()
    ax4.axhline(y=bw_mean, color='#FFD740', linestyle='--', alpha=0.5, linewidth=0.8)
    
    ax4.set_ylabel('BW%', color='white', fontsize=10)
    ax4.set_xlabel(arabic('التاريخ'), color='white', fontsize=11)
    
    # تنسيق التاريخ
    ax4.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax4.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # إخفاء تواريخ المحاور العلوية
    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    plt.setp(ax3.get_xticklabels(), visible=False)
    
    plt.tight_layout()
    
    # حفظ الصورة
    filename = f'bollinger_{symbol.replace(".SR", "")}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', 
                facecolor='#0a0a1a', edgecolor='none')
    print(f"💾 تم حفظ الرسم: {filename}")
    
    plt.show()
    
    return df_plot


def print_analysis(df, stock_name):
    """
    طباعة تحليل نصي مفصل
    """
    last = df.iloc[-1]
    
    print("\n" + "="*60)
    print(f"📊 تحليل بولينجر باند - {stock_name}")
    print("="*60)
    print(f"📅 التاريخ: {last.name.strftime('%Y-%m-%d')}")
    print(f"💰 السعر الحالي: {last['Close']:.2f} ريال")
    print(f"📈 أعلى سعر: {last['High']:.2f} ريال")
    print(f"📉 أدنى سعر: {last['Low']:.2f} ريال")
    print("-"*60)
    print(f"🔵 الباند العلوي: {last['Upper_Band']:.2f}")
    print(f"🟡 المتوسط SMA20: {last['SMA']:.2f}")
    print(f"🟢 الباند السفلي: {last['Lower_Band']:.2f}")
    print(f"📏 عرض الباند: {last['Bandwidth']:.2f}%")
    print(f"📐 %B: {last['Percent_B']:.4f}")
    print("-"*60)
    
    # تحليل الوضع
    pb = last['Percent_B']
    bw = last['Bandwidth']
    bw_mean = df['Bandwidth'].mean()
    
    print("🔍 التحليل:")
    
    if pb > 1:
        print("  ⚠️  السعر فوق الباند العلوي - تشبع شرائي قوي!")
        print("  💡 احتمال تصحيح هبوطي قريب")
    elif pb > 0.8:
        print("  🔶 السعر قريب من الباند العلوي - منطقة مقاومة")
        print("  💡 يفضل الحذر من الشراء")
    elif pb < 0:
        print("  ⚠️  السعر تحت الباند السفلي - تشبع بيعي قوي!")
        print("  💡 احتمال ارتداد صعودي قريب")
    elif pb < 0.2:
        print("  🔷 السعر قريب من الباند السفلي - منطقة دعم")
        print("  💡 فرصة شراء محتملة")
    elif 0.4 < pb < 0.6:
        print("  ⚪ السعر في المنطقة الوسطى - اتجاه محايد")
    
    if bw < bw_mean * 0.6:
        print("  🔻 الباند ضيق جداً (Squeeze) - توقع حركة قوية قريبة!")
    elif bw > bw_mean * 1.5:
        print("  🔺 الباند واسع - تقلبات عالية")
    
    # إشارات الأيام الأخيرة
    recent_signals = df[df['Signal'].isin(['BUY', 'SELL'])].tail(5)
    if not recent_signals.empty:
        print("\n📌 آخر الإشارات:")
        for idx, row in recent_signals.iterrows():
            signal_text = "🟢 شراء" if row['Signal'] == 'BUY' else "🔴 بيع"
            print(f"  {idx.strftime('%Y-%m-%d')}: {signal_text} @ {row['Close']:.2f}")
    
    # حساب المسافة من الباندات
    dist_upper = ((last['Upper_Band'] - last['Close']) / last['Close']) * 100
    dist_lower = ((last['Close'] - last['Lower_Band']) / last['Close']) * 100
    
    print(f"\n📏 المسافة من الباند العلوي: {dist_upper:.2f}%")
    print(f"📏 المسافة من الباند السفلي: {dist_lower:.2f}%")
    print("="*60)


def interactive_menu():
    """
    القائمة التفاعلية
    """
    print("\n" + "🇸🇦"*20)
    print("    مؤشر بولينجر باند - السوق السعودي (تداول)")
    print("🇸🇦"*20)
    
    print("\n📋 الأسهم المتاحة:")
    print("-"*45)
    
    stocks_list = list(SAUDI_STOCKS.items())
    for i, (symbol, name) in enumerate(stocks_list, 1):
        print(f"  {i:2d}. {name:<20s} ({symbol})")
    
    print(f"\n  {len(stocks_list)+1}. إدخال رمز سهم آخر")
    print("-"*45)
    
    while True:
        try:
            choice = input("\n🔢 اختر رقم السهم: ").strip()
            choice = int(choice)
            
            if 1 <= choice <= len(stocks_list):
                symbol, name = stocks_list[choice - 1]
            elif choice == len(stocks_list) + 1:
                symbol = input("📝 أدخل رمز السهم (مثال: 2222.SR): ").strip()
                if not symbol.endswith('.SR'):
                    symbol += '.SR'
                name = input("📝 أدخل اسم السهم: ").strip()
                if not name:
                    name = symbol
            else:
                print("❌ اختيار غير صحيح!")
                continue
            break
        except ValueError:
            print("❌ أدخل رقم صحيح!")
    
    # اختيار الفترة
    print("\n📅 اختر الفترة الزمنية:")
    print("  1. شهر واحد")
    print("  2. 3 أشهر")
    print("  3. 6 أشهر (افتراضي)")
    print("  4. سنة")
    print("  5. سنتين")
    
    period_map = {'1': '1mo', '2': '3mo', '3': '6mo', '4': '1y', '5': '2y'}
    period_choice = input("🔢 اختيارك (3): ").strip() or '3'
    period = period_map.get(period_choice, '6mo')
    
    # اختيار إعدادات البولينجر
    print("\n⚙️ إعدادات البولينجر:")
    bb_period = input("📊 فترة المتوسط المتحرك (20): ").strip() or '20'
    bb_std = input("📊 عدد الانحرافات المعيارية (2): ").strip() or '2'
    
    bb_period = int(bb_period)
    bb_std = float(bb_std)
    
    # جلب البيانات والرسم
    df = get_stock_data(symbol, period)
    
    if df is not None and not df.empty:
        df_result = plot_bollinger_chart(df, symbol, name, bb_period, bb_std)
        if df_result is not None:
            print_analysis(df_result, name)
    else:
        print("❌ فشل في جلب البيانات!")


def quick_analysis(symbol='2222.SR', name='أرامكو', period='6mo'):
    """
    تحليل سريع بدون قائمة تفاعلية
    """
    df = get_stock_data(symbol, period)
    if df is not None:
        df_result = plot_bollinger_chart(df, symbol, name)
        if df_result is not None:
            print_analysis(df_result, name)
    return df


# ============================================
# التشغيل الرئيسي
# ============================================
if __name__ == "__main__":
    print("🚀 اختر طريقة التشغيل:")
    print("  1. القائمة التفاعلية")
    print("  2. تحليل سريع (أرامكو)")
    print("  3. تحليل سريع (الراجحي)")
    print("  4. تحليل متعدد (أهم 5 أسهم)")
    
    mode = input("\n🔢 اختيارك: ").strip() or '1'
    
    if mode == '1':
        interactive_menu()
    
    elif mode == '2':
        quick_analysis('2222.SR', 'أرامكو السعودية')
    
    elif mode == '3':
        quick_analysis('1120.SR', 'الراجحي')
    
    elif mode == '4':
        top_stocks = [
            ('2222.SR', 'أرامكو'),
            ('1120.SR', 'الراجحي'),
            ('2010.SR', 'سابك'),
            ('7010.SR', 'STC'),
            ('1180.SR', 'الأهلي'),
        ]
        for sym, nm in top_stocks:
            try:
                quick_analysis(sym, nm, '6mo')
            except Exception as e:
                print(f"❌ خطأ في {nm}: {e}")
                continue
