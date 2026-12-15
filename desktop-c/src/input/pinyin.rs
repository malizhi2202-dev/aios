use super::{InputError, InputEvent, Key};

const COMPOSITION_CAPACITY: usize = 64;
const MAX_CANDIDATES: usize = 5;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CandidateList {
    entries: [&'static str; MAX_CANDIDATES],
    len: u8,
}

impl CandidateList {
    pub const fn empty() -> Self {
        Self {
            entries: [""; MAX_CANDIDATES],
            len: 0,
        }
    }

    fn from_entries(entries: &[&'static str]) -> Self {
        let mut list = Self::empty();
        let mut index = 0;
        while index < entries.len() && index < MAX_CANDIDATES {
            list.entries[index] = entries[index];
            index += 1;
        }
        list.len = index as u8;
        list
    }

    pub const fn len(&self) -> usize {
        self.len as usize
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, index: usize) -> Option<&'static str> {
        if index < self.len() {
            Some(self.entries[index])
        } else {
            None
        }
    }

    pub fn as_slice(&self) -> &[&'static str] {
        &self.entries[..self.len()]
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ComposerUpdate {
    composition: [u8; COMPOSITION_CAPACITY],
    composition_len: u8,
    pub candidates: CandidateList,
    pub candidate_count: u8,
    pub selected_candidate: u8,
    pub commit_candidate: Option<u8>,
}

impl ComposerUpdate {
    pub fn composition(&self) -> &str {
        core::str::from_utf8(&self.composition[..self.composition_len as usize]).unwrap_or("")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PinyinComposer {
    composition: [u8; COMPOSITION_CAPACITY],
    composition_len: usize,
    candidates: CandidateList,
    selected_candidate: u8,
    page: usize,
    matched:usize,
    syllable:usize,
    homophones:&'static str,
    pending_space:bool,
}

impl PinyinComposer {
    pub const fn new() -> Self {
        Self {
            composition: [0; COMPOSITION_CAPACITY],
            composition_len: 0,
            candidates: CandidateList::empty(),
            selected_candidate: 0,
            page: 0,
            matched:0,
            syllable:0,
            homophones:"",
            pending_space:false,
        }
    }

    pub fn composition(&self) -> &str {
        core::str::from_utf8(&self.composition[..self.composition_len]).unwrap_or("")
    }
    pub fn candidates(&self) -> &[&'static str] { self.candidates.as_slice() }
    pub fn selected(&self) -> u8 { self.selected_candidate }

    pub fn page(&self)->usize {self.page}
    pub fn page_count(&self)->usize {
        usize::from(self.matched>self.syllable)+self.homophones.chars().count().div_ceil(MAX_CANDIDATES)
    }

    fn go_to(&mut self,page:usize) {
        let words=usize::from(self.matched>self.syllable);
        if page>=self.page_count(){return;}
        if page<words {
            self.candidates=phrases(&self.composition[..self.matched]);
        }else{
            let mut list=CandidateList::empty();
            for (i,c) in self.homophones.char_indices().skip((page-words)*MAX_CANDIDATES).take(MAX_CANDIDATES) {
                list.entries[list.len as usize]=&self.homophones[i..i+c.len_utf8()];
                list.len+=1;
            }
            self.candidates=list;
        }
        self.page=page;
        self.selected_candidate=0;
    }

    pub fn feed(&mut self, event: InputEvent) -> ComposerUpdate {
        let mut commit_candidate = None;
        if event.pressed && !event.modifiers.control && !event.modifiers.alt {
            // Clients can defer a space commit. If they keep composing, keep
            // that space as a syllable boundary instead of silently losing it.
            if self.pending_space && matches!(event.key,Key::Ascii(b'a'..=b'z'|b'A'..=b'Z')) {
                self.push(b' ');
            }
            self.pending_space=false;
            match event.key {
                Key::PageDown|Key::ArrowDown|Key::ArrowRight => self.go_to(self.page+1),
                Key::PageUp|Key::ArrowUp|Key::ArrowLeft => self.go_to(self.page.saturating_sub(1)),
                Key::Home=>self.go_to(0),
                Key::End=>self.go_to(self.page_count().saturating_sub(1)),
                Key::Ascii(code) => {
                    let character = event
                        .unicode
                        .map(|value| value as u32)
                        .unwrap_or(code as u32);
                    if character <= u8::MAX as u32 {
                        let byte = (character as u8).to_ascii_lowercase();
                        if matches!(byte,b'-'|b'='|b'+') {
                            let page=if byte==b'-'{self.page.saturating_sub(1)}else{self.page+1};
                            self.go_to(page);
                        } else if byte==b' ' && !self.candidates.is_empty() {
                            self.pending_space=true;
                            commit_candidate=Some(self.selected_candidate);
                        } else if byte.is_ascii_alphabetic() || byte == b' ' {
                            self.push(byte);
                        } else if (b'1'..=b'5').contains(&byte)
                            && self.candidates.len() >= (byte - b'0') as usize
                        {
                            self.selected_candidate = byte - b'1';
                        }
                    }
                }
                Key::Backspace => self.backspace(),
                Key::Escape => self.clear(),
                Key::Enter => {
                    if (self.selected_candidate as usize) < self.candidates.len() {
                        commit_candidate = Some(self.selected_candidate);
                    }
                }
                _ => {}
            }
        }

        ComposerUpdate {
            composition: self.composition,
            composition_len: self.composition_len as u8,
            candidates: self.candidates,
            candidate_count: self.candidates.len() as u8,
            selected_candidate: self.selected_candidate,
            commit_candidate,
        }
    }

    pub fn commit(&mut self, candidate: u8, output: &mut [u8]) -> Result<usize, InputError> {
        let value = self
            .candidates
            .get(candidate as usize)
            .ok_or(InputError::InvalidCandidate)?;
        let bytes = value.as_bytes();
        if output.len() < bytes.len() {
            return Err(InputError::OutputTooSmall);
        }

        output[..bytes.len()].copy_from_slice(bytes);
        let end=self.composition_len;
        let mut consumed=if self.page==0 {self.matched} else {self.syllable};
        while consumed<end && self.composition[consumed]==b' ' {consumed+=1;}
        self.composition.copy_within(consumed..end,0);
        self.composition_len=end-consumed;
        self.composition[self.composition_len..].fill(0);
        self.pending_space=false;
        self.refresh();
        Ok(bytes.len())
    }

    fn push(&mut self, byte: u8) {
        if self.composition_len == COMPOSITION_CAPACITY {
            return;
        }
        if byte == b' '
            && (self.composition_len == 0
                || self.composition[self.composition_len - 1] == b' ')
        {
            return;
        }
        self.composition[self.composition_len] = byte;
        self.composition_len += 1;
        self.refresh();
    }

    fn backspace(&mut self) {
        if self.composition_len == 0 {
            return;
        }
        self.composition_len -= 1;
        self.composition[self.composition_len] = 0;
        self.refresh();
    }

    fn refresh(&mut self){
        self.page=0;
        self.selected_candidate=0;
        self.matched=0;
        self.syllable=0;
        self.candidates=CandidateList::empty();
        self.homophones="";
        // Keep the best phrase and the longest initial syllable separately.
        // Picking a character from a later page consumes only that syllable.
        for n in (1..=self.composition_len).rev(){
            let prefix=&self.composition[..n];
            if self.matched==0 && !phrases(prefix).is_empty(){self.matched=n;}
            if n>6 {continue;}
            if let Some(chars)=characters(core::str::from_utf8(prefix).unwrap_or("")){
                self.syllable=n;
                self.matched=self.matched.max(n);
                self.homophones=chars;
                break;
            }
        }
        self.go_to(0);
    }

    fn clear(&mut self) {
        self.pending_space=false;
        self.matched=0;
        self.syllable=0;
        self.homophones="";
        self.composition = [0; COMPOSITION_CAPACITY];
        self.composition_len = 0;
        self.page=0;
        self.candidates = CandidateList::empty();
        self.selected_candidate = 0;
    }
}

impl Default for PinyinComposer {
    fn default() -> Self {
        Self::new()
    }
}

fn phrases(spelling: &[u8]) -> CandidateList {
    match spelling {
        b"zenmeshuruzhongwen" => CandidateList::from_entries(&["怎么输入中文"]),
        b"quxiaorenwu" => CandidateList::from_entries(&["取消任务"]),
        b"ninengzuoshenme" => CandidateList::from_entries(&["你能做什么"]),
        b"zenmezuo" => CandidateList::from_entries(&["怎么做"]),
        b"zaijian" => CandidateList::from_entries(&["再见"]),
        b"moxing" => CandidateList::from_entries(&["模型"]),
        b"xiexie" => CandidateList::from_entries(&["谢谢"]),
        b"shenpi" => CandidateList::from_entries(&["审批"]),
        b"pinyin" => CandidateList::from_entries(&["拼音"]),
        b"zhongwen" => CandidateList::from_entries(&["中文"]),
        b"bangzhu" => CandidateList::from_entries(&["帮助"]),
        b"dakaizhongduan" => CandidateList::from_entries(&["打开终端"]),
        b"zhongduan" => CandidateList::from_entries(&["终端"]),
        b"nishishui" => CandidateList::from_entries(&["你是谁"]),
        b"da kai" | b"dakai" => CandidateList::from_entries(&["打开"]),
        b"wang ye" | b"wangye" => CandidateList::from_entries(&["网页"]),
        b"ni hao" | b"nihao" => {
            CandidateList::from_entries(&["你好", "拟好", "你号", "尼好", "泥好"])
        }
        b"ren wu" | b"renwu" => CandidateList::from_entries(&["任务"]),
        b"hui xian" | b"huixian" => CandidateList::from_entries(&["回显"]),
        b"cha xun" | b"chaxun" => CandidateList::from_entries(&["查询"]),
        b"gong zuo tai" | b"gongzuotai" => CandidateList::from_entries(&["工作台"]),
        b"tong yi" | b"tongyi" => CandidateList::from_entries(&["同意"]),
        b"qu xiao" | b"quxiao" => CandidateList::from_entries(&["取消"]),
        b"shijie"=>CandidateList::from_entries(&["世界","时间","师姐"]),
        b"chuangjian"=>CandidateList::from_entries(&["创建"]),
        b"xinjian"=>CandidateList::from_entries(&["新建","信件"]),
        b"wenjian"=>CandidateList::from_entries(&["文件"]),
        b"yige"=>CandidateList::from_entries(&["一个"]),
        b"bangwo"=>CandidateList::from_entries(&["帮我"]),
        b"qingbangwo"=>CandidateList::from_entries(&["请帮我"]),
        b"keyi"=>CandidateList::from_entries(&["可以"]),
        b"shuru"=>CandidateList::from_entries(&["输入"]),
        b"ceshi"=>CandidateList::from_entries(&["测试"]),
        b"jilu"=>CandidateList::from_entries(&["记录"]),
        b"jintian"=>CandidateList::from_entries(&["今天"]),
        b"tianqi"=>CandidateList::from_entries(&["天气"]),
        b"shenme"=>CandidateList::from_entries(&["什么"]),
        b"weishenme"=>CandidateList::from_entries(&["为什么"]),
        b"woxiang"=>CandidateList::from_entries(&["我想"]),
        b"nengbuneng"=>CandidateList::from_entries(&["能不能"]),
        b"nihaoshijie"=>CandidateList::from_entries(&["你好世界"]),
        b"nihaoma"=>CandidateList::from_entries(&["你好吗"]),
        b"chuangjianwenjian" => CandidateList::from_entries(&["创建文件"]),
        b"xinjianwenjian" => CandidateList::from_entries(&["新建文件"]),
        b"chuangjianyigewenjian" => CandidateList::from_entries(&["创建一个文件"]),
        b"bangwochuangjianyigewenjian"=>CandidateList::from_entries(&["帮我创建一个文件"]),
        b"qingbangwochuangjianyigewenjian"=>CandidateList::from_entries(&["请帮我创建一个文件"]),
        _ => CandidateList::empty(),
    }
}

fn characters(key:&str)->Option<&'static str> {
    include_str!("pinyin-characters.txt").lines().find_map(|row|
        row.strip_prefix(key)?.strip_prefix(' '))
}
