import React from 'react';

function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*|\[[^\]]+\]\([^)]+\))/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith('**') && token.endsWith('**')) {
      nodes.push(<strong key={key++}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith('`') && token.endsWith('`')) {
      nodes.push(<code key={key++} className="cs-md-inline-code">{token.slice(1, -1)}</code>);
    } else if (token.startsWith('*') && token.endsWith('*')) {
      nodes.push(<em key={key++}>{token.slice(1, -1)}</em>);
    } else if (token.startsWith('[')) {
      const linkMatch = token.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      if (linkMatch) {
        nodes.push(
          <a key={key++} href={linkMatch[2]} target="_blank" rel="noreferrer" className="cs-md-link">
            {linkMatch[1]}
          </a>
        );
      } else {
        nodes.push(token);
      }
    }
    lastIndex = match.index + token.length;
  }
  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

export const MarkdownContent: React.FC<{ content: string }> = ({ content }) => {
  // Split fenced code blocks first
  const segments = content.split(/(```[\s\S]*?```)/g);

  return (
    <div className="cs-md">
      {segments.map((seg, idx) => {
        if (seg.startsWith('```') && seg.endsWith('```')) {
          const inner = seg.slice(3, -3).replace(/^\w*\n/, '');
          return (
            <pre key={idx} className="cs-md-pre">
              <code>{inner}</code>
            </pre>
          );
        }

        const lines = seg.split('\n');
        const elements: React.ReactNode[] = [];
        let listItems: string[] = [];
        let listType: 'ul' | 'ol' | null = null;

        const flushList = (keyPrefix: string) => {
          if (!listItems.length || !listType) return;
          const Tag = listType;
          elements.push(
            <Tag key={`${keyPrefix}-list-${elements.length}`} className="cs-md-list">
              {listItems.map((item, li) => (
                <li key={li}>{renderInline(item)}</li>
              ))}
            </Tag>
          );
          listItems = [];
          listType = null;
        };

        lines.forEach((rawLine, lineIdx) => {
          const line = rawLine.trimEnd();
          const headingMatch = line.match(/^\s{0,3}(#{1,4})\s+(.+)$/);
          const ulMatch = line.match(/^\s*[-*+]\s+(.+)$/);
          const olMatch = line.match(/^\s*\d+\.\s+(.+)$/);

          if (headingMatch) {
            flushList(`${idx}-${lineIdx}`);
            const level = headingMatch[1].length;
            elements.push(
              <div key={`${idx}-${lineIdx}`} className={`cs-md-h cs-md-h${level}`}>
                {renderInline(headingMatch[2])}
              </div>
            );
          } else if (ulMatch) {
            if (listType === 'ol') flushList(`${idx}-${lineIdx}`);
            listType = 'ul';
            listItems.push(ulMatch[1]);
          } else if (olMatch) {
            if (listType === 'ul') flushList(`${idx}-${lineIdx}`);
            listType = 'ol';
            listItems.push(olMatch[1]);
          } else if (/^\s*[-*_]{3,}\s*$/.test(line)) {
            flushList(`${idx}-${lineIdx}`);
            elements.push(<hr key={`${idx}-${lineIdx}`} className="cs-md-hr" />);
          } else if (!line.trim()) {
            flushList(`${idx}-${lineIdx}`);
          } else {
            flushList(`${idx}-${lineIdx}`);
            elements.push(
              <p key={`${idx}-${lineIdx}`} className="cs-md-p">
                {renderInline(line)}
              </p>
            );
          }
        });
        flushList(`${idx}-end`);
        return <React.Fragment key={idx}>{elements}</React.Fragment>;
      })}
    </div>
  );
};
